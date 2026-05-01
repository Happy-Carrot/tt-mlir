# 教程：扩展 Matmul 算子 —— 添加属性、验证（Verify）逻辑与测试

本教程将带你完成在 tt-mlir 中扩展现有 `matmul` 算子的全过程。具体包括：

1. **为已有 op 添加一个新属性**（同时覆盖 TTIR 与 TTNN dialect）
2. **新增验证（verification）逻辑**来校验该属性
3. **更新 TTIR → TTNN 的转换**以透传新属性
4. **为新属性编写正向与反向测试**

我们使用一个假设的 `alpha` 属性（一个对 matmul 结果进行缩放的浮点系数）作为贯穿示例：

```
result = alpha * (A @ B)
```

> **注意：** 本教程聚焦在 dialect 定义、verifier（验证器）、conversion（转换）与测试层面。
> 关于完整端到端指南（包含 flatbuffer schema、runtime、EmitC/EmitPy、OpModel 以及
> builder 等），请参阅 [Adding an Op](adding-an-op.md) 以及
> `.claude/skills/add-op/SKILL.md` 参考。

---

## 前置条件（Prerequisites）

开始前，请确认你能成功构建并跑通测试：

```bash
source env/activate
cmake -G Ninja -B build -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build
cmake --build build --target check-ttmlir
```

---

## 第 1 步：理解现有 Matmul Op

在修改之前，我们先回顾当前的 matmul 定义。

### TTIR Dialect（设备无关）

**文件：** `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

```tablegen
def TTIR_MatmulOp : TTIR_NamedOp<"matmul"> {
    let summary = "Matrix multiplication operation.";
    let description = [{...}];

    let arguments = (ins AnyRankedTensor:$a,
                         AnyRankedTensor:$b,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_b);

    let results = (outs AnyRankedTensor:$result);

    let hasVerifier = 1;
    let hasCanonicalizer = 1;
}
```

关键观察点：
- **基类：** `TTIR_NamedOp`（用于非 elementwise、非 DPS 的 op）。
- **输入：** 两个 ranked tensor：`$a` 与 `$b`。
- **属性：** `transpose_a` 与 `transpose_b`，均为 bool，默认值为 `false`。
- **Verifier（验证器）：** 已开启（`hasVerifier = 1`），实现位于 `lib/Dialect/TTIR/IR/TTIROps.cpp`。

### TTNN Dialect（设备相关）

**文件：** `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

```tablegen
def TTNN_MatmulOp : TTNN_Op<"matmul", [TTNN_ComputeKernelConfigOpInterface]> {
    let arguments = (ins AnyRankedTensor:$a,
                         AnyRankedTensor:$b,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
                         OptionalAttr<AnyAttrOf<[...]>>:$matmul_program_config,
                         OptionalAttr<StrAttr>:$activation,
                         OptionalAttr<TTNN_DeviceComputeKernelConfig>:$compute_config);

    let results = (outs AnyRankedTensor:$result);
    let hasVerifier = 1;
}
```

TTNN 版本包含额外的设备相关属性（`matmul_program_config`、`activation`、`compute_config`），而 TTIR 版本不包含这些。

### 现有 Verifier

**文件：** `lib/Dialect/TTIR/IR/TTIROps.cpp`

当前 `MatmulOp::verify()` 会检查：
1. 两个输入都至少是 1D tensor。
2. 内维度在可选转置后是兼容的。
3. batch 维度满足 broadcast 兼容性。
4. 输出 shape 与期望 shape 一致。

---

## 第 2 步：为 TTIR 定义添加新属性

我们添加一个 `alpha` 属性——一个默认值为 `1.0` 的浮点缩放系数。

### 2a. 更新 Tablegen 定义

**文件：** `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

找到 `TTIR_MatmulOp` 定义，在 `arguments` 中加入新属性：

```tablegen
def TTIR_MatmulOp : TTIR_NamedOp<"matmul"> {
    let summary = "Matrix multiplication operation.";
    let description = [{
      ...existing description...

      Attributes:
      - `transpose_a` (Boolean, default=false): Whether to transpose tensor `a`.
      - `transpose_b` (Boolean, default=false): Whether to transpose tensor `b`.
      - `alpha` (Float, default=1.0): Scaling factor applied to the result.
    }];

    let arguments = (ins AnyRankedTensor:$a,
                         AnyRankedTensor:$b,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
                         DefaultValuedAttr<F32Attr, "1.0">:$alpha);

    let results = (outs AnyRankedTensor:$result);

    let hasVerifier = 1;
    let hasCanonicalizer = 1;
}
```

**这里发生了什么：**
- `DefaultValuedAttr<F32Attr, "1.0">:$alpha` 添加了一个名为 `alpha` 的 32 位浮点属性，默认值为 `1.0`。
- 这会自动生成访问器方法：`getAlpha()` 返回 `FloatAttr`，`getAlphaAttr()` 返回原始 attribute。
- 常见属性类型：
  - `BoolAttr` — 布尔（`true`/`false`）
  - `F32Attr` — 32 位浮点
  - `SI32Attr` — 有符号 32 位整数
  - `I64Attr` — 64 位整数
  - `StrAttr` — 字符串
  - `DenseI64ArrayAttr` — 64 位整数数组
  - `OptionalAttr<...>` — 可选（可能不存在）
  - `DefaultValuedAttr<Type, "default">` — 带默认值

### 2b. 重新构建以生成访问器

修改 `.td` 文件后，重新构建：

```bash
source env/activate
cmake --build build
```

tablegen 编译器会自动生成 C++ 访问器方法（`getAlpha()`、`setAlpha()` 等）。

---

## 第 3 步：为新属性添加验证逻辑

### 3a. TTIR Verifier

**文件：** `lib/Dialect/TTIR/IR/TTIROps.cpp`

找到 `MatmulOp::verify()`，加入对 `alpha` 的校验。在该示例中，我们要求 `alpha` 是非零且有限（finite）的数：

```cpp
::mlir::LogicalResult mlir::tt::ttir::MatmulOp::verify() {
  ::mlir::RankedTensorType inputAType = getA().getType();
  ::mlir::RankedTensorType inputBType = getB().getType();
  ::mlir::RankedTensorType outputType = getType();

  // ---- 新增：验证 alpha 属性 ----
  float alpha = getAlpha().convertToFloat();
  if (alpha == 0.0f) {
    return emitOpError("alpha must be non-zero");
  }
  if (std::isinf(alpha) || std::isnan(alpha)) {
    return emitOpError("alpha must be a finite number");
  }
  // ---- 新增验证结束 ----

  // ...现有 shape 验证逻辑保持不变...

  return success();
}
```

**Verifier 代码的重要规范：**
- 用 `emitOpError("message")` 上报错误——它会自动包含 op 名称。
- 直接 `return emitOpError(...)`（它会返回 `failure()`）。
- 尽量将属性校验放在最前面、早于 shape 检查。
- **绝不要**在 pattern rewriter 中使用 `emitOpError()`。在 verifier（如本例）中是正确的；在 rewrite pattern 中应使用 `rewriter.notifyMatchFailure()`。

### 3b. TTNN Verifier（如有需要）

**文件：** `lib/Dialect/TTNN/IR/TTNNOps.cpp`

如果 TTNN 版本也包含 `alpha` 属性，则在 `ttnn::MatmulOp::verify()` 中加入相同校验。TTNN verifier 还可能追加设备相关约束。

---

## 第 4 步：把属性加到 TTNN Dialect

### 4a. 更新 TTNN Tablegen

**文件：** `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

加入 `alpha` 属性：

```tablegen
def TTNN_MatmulOp : TTNN_Op<"matmul", [TTNN_ComputeKernelConfigOpInterface]> {
    let arguments = (ins AnyRankedTensor:$a,
                         AnyRankedTensor:$b,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
                         DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
                         DefaultValuedAttr<F32Attr, "1.0">:$alpha,
                         OptionalAttr<AnyAttrOf<[...]>>:$matmul_program_config,
                         OptionalAttr<StrAttr>:$activation,
                         OptionalAttr<TTNN_DeviceComputeKernelConfig>:$compute_config);

    let results = (outs AnyRankedTensor:$result);
    let hasVerifier = 1;
}
```

---

## 第 5 步：更新 TTIR → TTNN 转换

**文件：** `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp`

转换 pattern 必须透传新属性：

```cpp
class MatmulOpConversionPattern : public OpConversionPattern<ttir::MatmulOp> {
public:
  using OpConversionPattern<ttir::MatmulOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttir::MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp = rewriter.replaceOpWithNewOp<ttnn::MatmulOp>(
        op, this->getTypeConverter()->convertType(op.getType()),
        adaptor.getA(),
        adaptor.getB(),
        adaptor.getTransposeA(),
        adaptor.getTransposeB(),
        adaptor.getAlpha(),            // <-- 透传新属性
        /*matmul_program_config=*/nullptr,
        /*activation=*/nullptr);   // 对 OptionalAttr 来说，nullptr 表示"缺省/不存在"

    if (auto attr = op->getAttr("ttcore.weight_dtype")) {
      newOp->setAttr("ttcore.weight_dtype", attr);
    }
    return success();
  }
};
```

**要点：**
- `replaceOpWithNewOp` 的参数顺序必须与 TTNN tablegen 定义中的 `arguments` 顺序一致。
- 使用 `adaptor.getAlpha()` 从源（TTIR）op 获取属性。

---

## 第 6 步：编写正向测试（Positive Tests）

### 6a. 基础转换测试

创建或更新测试文件：

**文件：** `test/ttmlir/Dialect/TTNN/matmul/simple_matmul.mlir`

```mlir
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t
module {
  func.func @forward(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    %1 = "ttir.matmul"(%arg0, %arg1) : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %1 : tensor<64x96xbf16>
  }
}
```

### 6b. 测试新属性

添加覆盖新 `alpha` 属性的测试用例：

**文件：** `test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir`

```mlir
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

// 测试：alpha 使用默认值（不显式指定 alpha 也应当通过）。
module {
  func.func @matmul_default_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    %0 = "ttir.matmul"(%arg0, %arg1) : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// 测试：alpha 显式为正值。
module {
  func.func @matmul_positive_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    // CHECK-SAME: alpha = 2.000000e+00
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 2.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// 测试：alpha 为负值（依然合法——alpha 只要求非零且有限，但可以为负）。
module {
  func.func @matmul_negative_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    // CHECK-SAME: alpha = -1.000000e+00
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = -1.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// 测试：alpha 与 transpose 属性组合使用。
module {
  func.func @matmul_alpha_with_transpose(%arg0: tensor<64x128xbf16>, %arg1: tensor<64x128xbf16>) -> tensor<64x64xbf16> {
    // CHECK: "ttnn.matmul"
    // CHECK-SAME: alpha = 5.000000e-01
    // CHECK-SAME: transpose_b = true
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 0.5 : f32, transpose_b = true}> : (tensor<64x128xbf16>, tensor<64x128xbf16>) -> tensor<64x64xbf16>
    return %0 : tensor<64x64xbf16>
  }
}
```

**测试匹配模式说明：**
- `// RUN:` 行定义测试命令。
  - `ttmlir-opt --ttir-to-ttnn-backend-pipeline` 运行完整 TTIR → TTNN 转换 pipeline。
  - `FileCheck` 校验输出是否匹配期望模式。
- `// CHECK:` 匹配输出中的某一行。
- `// CHECK-SAME:` 匹配上一条 CHECK 同一行内容。
- `// -----` 用于在单个文件中分隔多个 module（需要 `--split-input-file`）。
- `<{alpha = 2.0 : f32}>` 是 MLIR 中设置 op attribute 的语法。

---

## 第 7 步：编写反向测试（Negative Tests）

反向测试用于验证：无效输入会被拒绝，并且错误信息符合预期。

**文件：** `test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir`

```mlir
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s
// matmul alpha 属性的反向测试。

// 测试：alpha = 0 应当被拒绝。
module {
  func.func @matmul_alpha_zero(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: error: 'ttir.matmul' op alpha must be non-zero
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 0.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// 测试：alpha = infinity 应当被拒绝。
// 注意：0x7F800000 是 f32 正无穷的 IEEE 754 十六进制表示。
module {
  func.func @matmul_alpha_inf(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: error: 'ttir.matmul' op alpha must be a finite number
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 0x7F800000 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}
```

**反向测试匹配模式说明：**
- `// RUN: not ttmlir-opt ...` —— `not` 前缀表示命令**预期失败**。
- `--split-input-file` 允许多个 module 由 `// -----` 分隔。
- `// CHECK: error: 'ttir.matmul' op ...` —— 校验错误信息的精确文本。
- 错误信息格式是 `'<dialect>.<op_name>' op <你的消息>`，由 `emitOpError()` 自动拼装。

---

## 第 8 步：运行并验证测试

### 运行所有 matmul 相关 lit 测试：

```bash
source env/activate

# 运行特定测试文件：
llvm-lit test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir
llvm-lit test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir

# 运行目录下所有 matmul 测试：
llvm-lit test/ttmlir/Dialect/TTIR/matmul/
llvm-lit test/ttmlir/Dialect/TTNN/matmul/

# 运行所有 compiler 测试（更全面）：
cmake --build build --target check-ttmlir
```

### 对变更做 lint：

```bash
source env/activate
pre-commit run --all-files
```

---

## 变更文件汇总

| 文件 | 变更 |
|------|------|
| `include/ttmlir/Dialect/TTIR/IR/TTIROps.td` | 为 `TTIR_MatmulOp` 添加 `alpha` 属性 |
| `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td` | 为 `TTNN_MatmulOp` 添加 `alpha` 属性 |
| `lib/Dialect/TTIR/IR/TTIROps.cpp` | 在 `MatmulOp::verify()` 中添加 alpha 校验 |
| `lib/Dialect/TTNN/IR/TTNNOps.cpp` | 在 `MatmulOp::verify()` 中添加 alpha 校验 |
| `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp` | 在转换 pattern 中透传 `alpha` |
| `test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir` | 正向测试 |
| `test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir` | 反向测试 |

---

## 常见模式与小贴士

### 属性类型速查表

| Tablegen 类型 | C++ 访问器类型 | MLIR 语法 |
|---------------|----------------|-----------|
| `BoolAttr` | `bool` | `true` / `false` |
| `F32Attr` | `APFloat` | `1.0 : f32` |
| `SI32Attr` | `int32_t`（有符号） | `42 : si32` |
| `I64Attr` | `int64_t` | `42 : i64` |
| `StrAttr` | `StringRef` | `"hello"` |
| `DenseI64ArrayAttr` | `DenseI64ArrayAttr` | `array<i64: 1, 2, 3>` |
| `DefaultValuedAttr<T, "v">` | 与 T 相同 | 省略 → 使用默认值 |
| `OptionalAttr<T>` | T（可为空） | 省略 → `nullptr` |

### Verifier 错误模式

```cpp
// 简单错误：
return emitOpError("dimension must be positive");
// 输出：error: 'ttir.matmul' op dimension must be positive

// 带动态值的错误：
return emitOpError("expected dimension ")
       << expected << " but got " << actual;
// 输出：error: 'ttir.matmul' op expected dimension 4 but got 3

// 成功：
return success();
```

### 测试 RUN 行常见写法

```mlir
// 正向测试（预期成功）:
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

// 反向测试（预期失败）:
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s

// 仅验证器测试（不走 pipeline，只 parse + verify）:
// RUN: not ttmlir-opt %s 2>&1 | FileCheck %s
```

### 超出本教程范围的内容

要完成一个新属性的完整端到端集成，你还需要更新：

1. **EmitC/EmitPy 转换** —— 将属性透传到生成的 C++/Python 代码
2. **Flatbuffer schema** —— 在 flatbuffer table 中添加字段
3. **Flatbuffer 序列化** —— 序列化/反序列化该属性
4. **Runtime** —— 调用 TTNN 库函数时使用该属性值
5. **OpModel** —— 在约束/运行时查询中包含该属性
6. **TTIRBuilder** —— 在 Python builder 参数中暴露该属性
7. **Golden functions** —— 在参考实现中考虑该属性

请参考 [Adding an Op](adding-an-op.md) 与 `.claude/skills/add-op/SKILL.md` 获取完整工作流。
