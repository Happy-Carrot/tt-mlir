# Swish / Swish_Beta 算子添加对话整理

> 说明：本文档整理本页对话中的关键结论、实施方案、可直接粘贴的代码草稿、负测模板与编译验证步骤。

## 1. 目标与背景

- 用户目标：梳理仓库支持算子，并以 **swish** 为例输出端到端新增教程。
- 关键澄清：仓库已存在 `silu`（`x * sigmoid(x)`）；因此新增练手建议使用 `swish_beta`（`x * sigmoid(beta * x)`）。

---

## 2. 端到端实施清单（9 步）

1. TTIR ODS：新增 `TTIR_SwishBetaOp`
2. TTNN ODS：新增 `TTNN_SwishBetaOp`
3. TTIR -> TTNN：注册 conversion pattern
4. TTNN OpModel：新增 `getOpConstraints/getOpRuntime`
5. TTNN -> EmitC：注册转换 pattern
6. Flatbuffer：扩展 `EltwiseUnaryOpType` 与序列化
7. Runtime：在 unary switch 中新增 `SwishBeta`
8. Dialect 测试：新增正向/负向 mlir
9. Silicon/EmitC 测试：补齐端到端路径

---

## 3. 可直接粘贴的首批代码草稿（来自对话）

> 说明：以下代码是“对话给出的首批 patch 草稿”，用于快速起步；真实落库前请按编译报错修正 API 细节。

### 3.1 TTIR ODS：`include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

```tablegen
def TTIR_SwishBetaOp : TTIR_ElementwiseUnaryWithFloatParameterOp<"swish_beta"> {
  let summary = "Elementwise Swish-Beta operation.";
  let description = [{
    Computes y = x * sigmoid(beta * x), where beta is a float attribute.
  }];
  let hasVerifier = 1;
}
```

### 3.2 TTNN ODS：`include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

```tablegen
def TTNN_SwishBetaOp : TTNN_ElementwiseUnaryWithFloatParameterOp<"swish_beta"> {
  let summary = "Eltwise swish_beta operation.";
  let description = [{
    Computes y = x * sigmoid(beta * x), where beta is a float attribute.
  }];
  let hasVerifier = 1;
}
```

### 3.3 TTIR->TTNN：`lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp`

```cpp
ElementwiseUnaryWithFloatParameterOpConversionPattern<ttir::SwishBetaOp,
                                                       ttnn::SwishBetaOp>,
```

### 3.4 TTNN OpModel：`lib/Dialect/TTNN/Interfaces/TTNNOpModelInterface.cpp`

```cpp
llvm::Expected<op_model::OpConstraints>
SwishBetaOp::getOpConstraints(const std::vector<TTNNLayoutAttr> &inputs,
                              const OpConfig &opConfig) {
  return detail::getUnaryOpConstraints(*this, inputs, opConfig);
}

llvm::Expected<size_t>
SwishBetaOp::getOpRuntime(const std::vector<TTNNLayoutAttr> &inputs,
                          const OpConfig &opConfig) {
  return detail::getUnaryOpRuntime(*this, inputs, opConfig);
}
```

### 3.5 TTNN->EmitC：`lib/Conversion/TTNNToEmitC/TTNNToEmitC.cpp`

```cpp
ElementwiseUnaryWithFloatParameterOpConversionPattern<
    mlir::tt::ttnn::SwishBetaOp>,
```

### 3.6 Flatbuffer 类型：`include/ttmlir/Target/TTNN/operations/eltwise.fbs`

```fbs
enum EltwiseUnaryOpType: uint32 {
  // ...
  Silu,
  SwishBeta,
  Hardsigmoid,
  // ...
}
```

### 3.7 Flatbuffer 序列化：`lib/Target/TTNN/TTNNToFlatbuffer.cpp`

```cpp
} else if constexpr (std::is_same_v<EltwiseUnaryOp, SwishBetaOp>) {
  type = ::tt::target::ttnn::EltwiseUnaryOpType::SwishBeta;
  paramsType = ::tt::target::ttnn::EltwiseUnaryOpParams::EltwiseOpWithFloatParams;
  auto parameter = op.getParameter().convertToFloat();
  params = ::tt::target::ttnn::CreateEltwiseOpWithFloatParams(*cache.fbb, parameter).Union();
}

if (auto swishBetaOp = dyn_cast<SwishBetaOp>(op); swishBetaOp) {
  return createOperation(cache, createEltwiseUnaryOp(cache, swishBetaOp),
                         debugString, locInfo);
}
```

### 3.8 Runtime 分发：`runtime/lib/ttnn/operations/eltwise/unary/unary.cpp`

```cpp
case ::tt::target::ttnn::EltwiseUnaryOpType::SwishBeta: {
  runEltwiseUnaryWithFloatParameterOp(
      op, tensorPool,
      [](const ::ttnn::Tensor &in, float beta,
         const std::optional<::ttnn::MemoryConfig> &memoryConfig,
         const std::optional<::ttnn::Tensor> &optionalOutputTensor,
         const std::optional<::ttnn::CoreRangeSet> &subCoreGrids) {
        (void)optionalOutputTensor;
        (void)subCoreGrids;
        // TODO: 若有直接 API，用 ::ttnn::swish_beta 替换
        auto scaled = ::ttnn::multiply(in, beta, memoryConfig);
        auto sig = ::ttnn::sigmoid(scaled, memoryConfig);
        return ::ttnn::multiply(in, sig, memoryConfig);
      });
  break;
}
```

---

## 4. Verifier 具体实现草稿（NaN/Inf/阈值）

> 对话后续明确要求：
> 1) 添加阈值检查；2) TTNN 也要验证。

### 4.1 TTIR verifier（`lib/Dialect/TTIR/IR/TTIROps.cpp`）

```cpp
::mlir::LogicalResult mlir::tt::ttir::SwishBetaOp::verify() {
  constexpr double kMaxAbsBeta = 10.0;
  const double beta = getParameter().getValueAsDouble();

  if (std::isnan(beta)) {
    return emitOpError() << "parameter `beta` must not be NaN";
  }
  if (std::isinf(beta)) {
    return emitOpError() << "parameter `beta` must be finite (got Inf)";
  }
  if (std::abs(beta) > kMaxAbsBeta) {
    return emitOpError() << "absolute value of `beta` must be <= "
                         << kMaxAbsBeta << ", but got " << beta;
  }
  return success();
}
```

### 4.2 TTNN verifier（`lib/Dialect/TTNN/IR/TTNNOps.cpp`）

```cpp
::mlir::LogicalResult mlir::tt::ttnn::SwishBetaOp::verify() {
  constexpr double kMaxAbsBeta = 10.0;
  const double beta = getParameter().getValueAsDouble();

  if (std::isnan(beta)) {
    return emitOpError() << "parameter `beta` must not be NaN";
  }
  if (std::isinf(beta)) {
    return emitOpError() << "parameter `beta` must be finite (got Inf)";
  }
  if (std::abs(beta) > kMaxAbsBeta) {
    return emitOpError() << "absolute value of `beta` must be <= "
                         << kMaxAbsBeta << ", but got " << beta;
  }
  return success();
}
```

---

## 5. 负测 mlir 草稿（来自对话）

### 5.1 TTIR 负测：`test/ttmlir/Dialect/TTIR/eltwise/unary/swish_beta/swish_beta_negative.mlir`

```mlir
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s

module {
  func.func @swish_beta_nan(%arg0: tensor<64x128xf32>) -> tensor<64x128xf32> {
    // CHECK: error: 'ttir.swish_beta' op parameter `beta` must not be NaN
    %0 = "ttir.swish_beta"(%arg0) <{parameter = 0x7FC00000 : f32}> : (tensor<64x128xf32>) -> tensor<64x128xf32>
    return %0 : tensor<64x128xf32>
  }
}

// -----

module {
  func.func @swish_beta_inf(%arg0: tensor<64x128xf32>) -> tensor<64x128xf32> {
    // CHECK: error: 'ttir.swish_beta' op parameter `beta` must be finite (got Inf)
    %0 = "ttir.swish_beta"(%arg0) <{parameter = 0x7F800000 : f32}> : (tensor<64x128xf32>) -> tensor<64x128xf32>
    return %0 : tensor<64x128xf32>
  }
}

// -----

module {
  func.func @swish_beta_threshold(%arg0: tensor<64x128xf32>) -> tensor<64x128xf32> {
    // CHECK: error: 'ttir.swish_beta' op absolute value of `beta` must be <= 10
    %0 = "ttir.swish_beta"(%arg0) <{parameter = 100.0 : f32}> : (tensor<64x128xf32>) -> tensor<64x128xf32>
    return %0 : tensor<64x128xf32>
  }
}
```

### 5.2 TTNN 负测：`test/ttmlir/Dialect/TTNN/eltwise/unary/swish_beta/swish_beta_negative.mlir`

```mlir
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s

module {
  func.func @swish_beta_nan(%arg0: tensor<64x128xf32>) -> tensor<64x128xf32> {
    // CHECK: error: 'ttnn.swish_beta' op parameter `beta` must not be NaN
    %0 = "ttnn.swish_beta"(%arg0) <{parameter = 0x7FC00000 : f32}> : (tensor<64x128xf32>) -> tensor<64x128xf32>
    return %0 : tensor<64x128xf32>
  }
}
```

---

## 6. 编译与验证步骤（对话建议）

1. `source env/activate`
2. `cmake -G Ninja -B build -DCMAKE_CXX_COMPILER_LAUNCHER=ccache`
3. `cmake --build build`
4. `llvm-lit test/ttmlir/Dialect/TTIR/eltwise/unary/swish_beta/swish_beta_negative.mlir`
5. `llvm-lit test/ttmlir/Dialect/TTNN/eltwise/unary/swish_beta/swish_beta_negative.mlir`
6. `cmake --build build --target check-ttmlir`
7. `pre-commit run --all-files`

---

## 7. 当前产出状态（客观）

- 已完成：方案、蓝图、代码草稿、负测模板、验证步骤、项目简述。
- 尚未完成：真实落库代码与完整编译/测试日志。

---

## 下载说明

文档路径：

- `docs/swish_operator_conversation_summary.md`

可直接在仓库中打开或下载。
