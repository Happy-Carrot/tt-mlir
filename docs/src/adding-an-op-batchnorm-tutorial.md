# 端到端算子添加教程：以 BatchNorm 为例

本教程以 BatchNorm（批归一化）算子为例，详细介绍如何在 tt-mlir 编译器中端到端地添加一个新算子。
BatchNorm 是一个典型的归一化算子，涉及多个输入张量、可选参数、属性配置等，非常适合作为教学示例。

> **前置知识**: 建议先阅读 [Adding an op](./adding-an-op.md)（基于 matmul 的基础教程），
> 本教程将更深入地讲解每一层的实现细节。

## 目录

- [概述](#概述)
- [步骤 1: TTIR 方言定义](#步骤-1-ttir-方言定义)
- [步骤 2: TTNN 方言定义](#步骤-2-ttnn-方言定义)
- [步骤 3: TTIR → TTNN 转换](#步骤-3-ttir--ttnn-转换)
- [步骤 4: StableHLO → TTIR 转换](#步骤-4-stablehlo--ttir-转换)
- [步骤 5: TTNN → EmitC 转换](#步骤-5-ttnn--emitc-转换)
- [步骤 6: TTNN → EmitPy 转换](#步骤-6-ttnn--emitpy-转换)
- [步骤 7: Flatbuffer 定义与序列化](#步骤-7-flatbuffer-定义与序列化)
- [步骤 8: 运行时实现](#步骤-8-运行时实现)
- [步骤 9: OpModel 接口](#步骤-9-opmodel-接口)
- [步骤 10: TTIRBuilder 与 Golden 函数](#步骤-10-ttirbuilder-与-golden-函数)
- [步骤 11: 测试](#步骤-11-测试)
- [步骤 12: TTIR 分解（BatchNorm 特有）](#步骤-12-ttir-分解batchnorm-特有)
- [验证方法](#验证方法)
- [完整文件清单](#完整文件清单)

---

## 概述

### 什么是 BatchNorm？

BatchNorm（批归一化）对输入张量按通道维度进行归一化处理。数学公式为：

```
batch_norm(x, scale, offset, mean, variance, epsilon, dimension) =
    (x - mean) / sqrt(variance + epsilon) * scale + offset
```

### tt-mlir 中的 BatchNorm 实现

在 tt-mlir 中，BatchNorm 被拆分为两个独立的算子：

- **`BatchNormInferenceOp`**：推理阶段使用预计算的均值和方差
- **`BatchNormTrainingOp`**：训练阶段计算批次统计量并更新滑动均值/方差

### 编译流水线

```
StableHLO (stablehlo.batch_norm_inference / stablehlo.batch_norm_training)
     │
     ▼  [StableHLOToTTIR]
TTIR  (ttir.batch_norm_inference / ttir.batch_norm_training)
     │
     ├──▶ [TTIRToTTIRDecomposition] ──▶ 分解为更底层的 TTIR 算子
     │
     ▼  [TTIRToTTNN]
TTNN  (ttnn.batch_norm_inference / ttnn.batch_norm_training)
     │
     ├──▶ [TTNNToEmitC]  ──▶ 生成 C++ 代码
     ├──▶ [TTNNToEmitPy] ──▶ 生成 Python 代码
     │
     ▼  [TTNNToFlatbuffer]
Flatbuffer 序列化
     │
     ▼
Runtime 运行时执行
```

---

## 步骤 1: TTIR 方言定义

TTIR（Tenstorrent IR）是设备无关的高层中间表示。在这一层定义算子的数学语义。

### 1a. Tablegen 定义

**文件**: `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

```tablegen
def TTIR_BatchNormInferenceOp : TTIR_NamedOp<"batch_norm_inference"> {
  let summary = "BatchNormInference operation";
  let description = [{
    Performs batch normalization inference on the input tensor. Normalizes the
    `operand` tensor across all dimensions except for the specified `dimension`
    (feature dimension) and produces the normalized result using pre-computed
    mean and variance.

    Mathematical definition: batch_norm(x, scale, offset, mean, variance, epsilon, dimension) =
      (x - mean) / sqrt(variance + epsilon) * scale + offset
  }];

  let arguments = (ins AnyRankedTensor:$operand,
                       AnyRankedTensor:$scale,
                       AnyRankedTensor:$offset,
                       AnyRankedTensor:$mean,
                       AnyRankedTensor:$variance,
                       F32Attr:$epsilon,
                       I32Attr:$dimension);

  let results = (outs AnyRankedTensor:$result);

  let hasVerifier = 1;
}
```

**关键要素解读**：

| 要素 | 说明 |
|------|------|
| `TTIR_NamedOp<"batch_norm_inference">` | 基类选择 `TTIR_NamedOp`，生成 `ttir.batch_norm_inference` 操作名 |
| `AnyRankedTensor:$operand` | 必需的张量输入（与 LayerNorm 的 `Optional<>` 不同，这里所有输入都是必需的） |
| `F32Attr:$epsilon` | 浮点标量属性，用于数值稳定性 |
| `I32Attr:$dimension` | 整数属性，指定通道维度 |
| `let hasVerifier = 1` | 启用验证器，稍后实现 |

**与 LayerNorm 的对比**：

```tablegen
// LayerNorm 使用 Optional<> 和 AttrSizedOperandSegments，因为 weight/bias 是可选的
def TTIR_LayerNormOp : TTIR_NamedOp<"layer_norm", [AttrSizedOperandSegments]> {
  let arguments = (ins AnyRankedTensor:$input,
                       Optional<AnyRankedTensor>:$weight,    // 可选
                       Optional<AnyRankedTensor>:$bias,      // 可选
                       DenseI64ArrayAttr:$normalized_shape,
                       DefaultValuedAttr<F32Attr, "1e-05">:$epsilon);
}

// BatchNorm 所有输入都是必需的，不需要 AttrSizedOperandSegments
def TTIR_BatchNormInferenceOp : TTIR_NamedOp<"batch_norm_inference"> {
  let arguments = (ins AnyRankedTensor:$operand,
                       AnyRankedTensor:$scale,     // 必需
                       AnyRankedTensor:$offset,    // 必需
                       AnyRankedTensor:$mean,      // 必需
                       AnyRankedTensor:$variance,  // 必需
                       F32Attr:$epsilon,
                       I32Attr:$dimension);
}
```

> **提示**: 当算子有可选操作数时，需要添加 `AttrSizedOperandSegments` trait 并在 MLIR 中使用
> `operandSegmentSizes` 属性来区分哪些可选操作数存在。BatchNorm 的所有输入都是必需的，
> 因此不需要此 trait。

### 1b. Training 变体

**文件**: `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

```tablegen
def TTIR_BatchNormTrainingOp : TTIR_NamedOp<"batch_norm_training"> {
  let summary = "BatchNormTraining operation";
  let description = [{
    Performs batch normalization during training on the input tensor.
    Produces the normalized result along with batch statistics.
  }];

  let arguments = (ins AnyRankedTensor:$operand,
                       AnyRankedTensor:$scale,
                       AnyRankedTensor:$offset,
                       AnyRankedTensor:$running_mean,
                       AnyRankedTensor:$running_variance,
                       F32Attr:$epsilon,
                       I32Attr:$dimension,
                       F32Attr:$momentum);

  let results = (outs AnyRankedTensor:$result,
                      AnyRankedTensor:$batch_mean,
                      AnyRankedTensor:$batch_variance);

  let hasVerifier = 1;
}
```

**关键差异**：
- 多了 `momentum` 属性（控制滑动平均的更新速率）
- **多输出**: 返回 3 个张量（归一化结果、批次均值、批次方差）

### 1c. 验证器实现

**文件**: `lib/Dialect/TTIR/IR/TTIROps.cpp`

```cpp
// 共享的 BatchNorm 验证逻辑
namespace {
static ::mlir::LogicalResult verifyBatchNormOp(mlir::Operation *op,
                                               mlir::RankedTensorType inputType,
                                               int64_t dimension) {
  int64_t inputRank = inputType.getRank();

  // 输入必须是 2D 到 5D
  if (inputRank < 2 || inputRank > 5) {
    return op->emitOpError(
               "input tensor must have rank between 2 and 5, got rank ")
           << inputRank;
  }

  // 维度属性必须在合法范围内
  if (dimension < 0 || dimension >= inputRank) {
    return op->emitOpError(
               "dimension attribute must be within input rank bounds, "
               "got dimension ")
           << dimension << " for rank " << inputRank;
  }

  return success();
}
} // namespace

::mlir::LogicalResult mlir::tt::ttir::BatchNormInferenceOp::verify() {
  return verifyBatchNormOp(getOperation(), getOperand().getType(),
                           getDimension());
}

::mlir::LogicalResult mlir::tt::ttir::BatchNormTrainingOp::verify() {
  return verifyBatchNormOp(getOperation(), getOperand().getType(),
                           getDimension());
}
```

**验证要点**：
1. TTIR 层的验证关注**数学语义**的正确性（不涉及设备特定约束）
2. 使用共享的辅助函数避免代码重复
3. 使用 `emitOpError` 而非 `rewriter.notifyMatchFailure`（因为这是在验证器中，不是在 pattern 中）

---

## 步骤 2: TTNN 方言定义

TTNN 方言直接对应 TTNN C++ 库的 API，包含设备相关的参数。

### 2a. Tablegen 定义

**文件**: `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

```tablegen
def TTNN_BatchNormInferenceOp : TTNN_Op<"batch_norm_inference",
    [AttrSizedOperandSegments, TTNN_ComputeKernelConfigOpInterface]> {
    let summary = "Batch normalization inference op.";
    let description = [{
      Batch normalization operation for inference over each channel on input tensor.
      Uses pre-computed mean and variance.
    }];

    let arguments = (ins AnyRankedTensor:$input,
                         Optional<AnyRankedTensor>:$running_mean,
                         Optional<AnyRankedTensor>:$running_var,
                         DefaultValuedAttr<F32Attr, "1e-05">:$epsilon,
                         Optional<AnyRankedTensor>:$weight,
                         Optional<AnyRankedTensor>:$bias,
                         OptionalAttr<TTNN_MemoryConfigAttr>:$memory_config,
                         OptionalAttr<TTNN_DeviceComputeKernelConfig>:$compute_config);

    let results = (outs AnyRankedTensor:$result);

    // 自定义构造器，简化创建过程
    let builders = [
      OpBuilder<(ins "Type":$result, "Value":$input,
                     "Value":$running_mean, "Value":$running_var,
                     "llvm::APFloat":$epsilon,
                     "Value":$weight, "Value":$bias,
                     "MemoryConfigAttr":$memory_config),
      [{
        build($_builder, $_state, result, input, running_mean, running_var,
              epsilon, weight, bias, memory_config, /*compute_config=*/nullptr);
      }]>
    ];

    let hasVerifier = 1;
}
```

**TTIR 与 TTNN 定义的区别**：

| 方面 | TTIR | TTNN |
|------|------|------|
| 基类 | `TTIR_NamedOp` | `TTNN_Op` |
| 操作数命名 | `operand, scale, offset, mean, variance` | `input, weight, bias, running_mean, running_var` |
| 设备参数 | 无 | `memory_config`, `compute_config` |
| 操作数可选性 | 全部必需 | `running_mean`, `running_var`, `weight`, `bias` 可选 |
| Traits | 无额外 trait | `AttrSizedOperandSegments`, `TTNN_ComputeKernelConfigOpInterface` |

> **为什么 TTNN 中操作数变为可选？**
> 因为 TTNN C++ 库的 `ttnn::batch_norm` API 中这些参数是 `std::optional` 的。
> TTNN 定义需要精确镜像 C++ API 签名。

### 2b. TTNN 验证器

**文件**: `lib/Dialect/TTNN/IR/TTNNOps.cpp`

```cpp
namespace {
template <typename OpType>
static ::mlir::LogicalResult verifyTTNNBatchNormOp(OpType op) {
  // TTNN 要求所有输入必须是 4D 张量
  if (op.getInput().getType().getRank() != 4) {
    return op.emitOpError("Input tensor must have rank 4");
  }
  if (op.getRunningMean().getType().getRank() != 4) {
    return op.emitOpError("Running mean tensor must have rank 4");
  }
  if (op.getRunningVar().getType().getRank() != 4) {
    return op.emitOpError("Running variance tensor must have rank 4");
  }
  if (op.getWeight().getType().getRank() != 4) {
    return op.emitOpError("Weight tensor must have rank 4");
  }
  if (op.getBias().getType().getRank() != 4) {
    return op.emitOpError("Bias tensor must have rank 4");
  }
  return success();
}
} // namespace

::mlir::LogicalResult mlir::tt::ttnn::BatchNormInferenceOp::verify() {
  return verifyTTNNBatchNormOp(*this);
}

::mlir::LogicalResult mlir::tt::ttnn::BatchNormTrainingOp::verify() {
  return verifyTTNNBatchNormOp(*this);
}
```

**TTNN 验证的特殊之处**：
- TTNN 层验证的是**设备特定**约束，而不是数学语义
- TTNN `batch_norm` 要求所有输入都是 4D（硬件限制）
- 即使 TTIR 支持 2D-5D 输入，到 TTNN 层时必须已经被 reshape/permute 为 4D

---

## 步骤 3: TTIR → TTNN 转换

**文件**: `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp`

### 3a. 合法性检查

```cpp
template <typename OpType, typename OpAdaptor>
static LogicalResult
checkBatchNormToTTNNLegality(OpType &op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter) {
  // TTNN batch_norm 要求 4D 输入
  if (mlir::cast<RankedTensorType>(adaptor.getOperand().getType()).getRank() != 4) {
    return rewriter.notifyMatchFailure(
        op, "Operand must be a 4-dimensional tensor");
  }

  // TTNN 只支持 dimension=1（通道维度）
  if (adaptor.getDimension() != 1) {
    return rewriter.notifyMatchFailure(op, "We can only exclude dimension 1");
  }

  return success();
}
```

> **重要**: 在 pattern rewriter 中**必须**使用 `rewriter.notifyMatchFailure()` 而不是
> `emitOpError()`。使用 `emitOpError()` 会导致 pattern 返回失败但 pass 仍然成功，
> 引发下游的 crash。

### 3b. Inference 转换模式

```cpp
class BatchNormInferenceOpConversionPattern
    : public OpConversionPattern<ttir::BatchNormInferenceOp> {
public:
  using OpConversionPattern<ttir::BatchNormInferenceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttir::BatchNormInferenceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LogicalResult legalityResult =
        checkBatchNormToTTNNLegality(op, adaptor, rewriter);
    if (failed(legalityResult)) {
      return legalityResult;
    }

    // 注意操作数的映射：TTIR 的 scale/offset/mean/variance
    // 对应 TTNN 的 weight/bias/running_mean/running_var
    rewriter.replaceOpWithNewOp<ttnn::BatchNormInferenceOp>(
        op, this->getTypeConverter()->convertType(op.getResult().getType()),
        adaptor.getOperand(),       // input
        adaptor.getMean(),          // running_mean
        adaptor.getVariance(),      // running_var
        adaptor.getEpsilon(),       // epsilon
        adaptor.getScale(),         // weight
        adaptor.getOffset(),        // bias
        /*memoryConfig*/ nullptr);
    return success();
  }
};
```

### 3c. Training 转换模式（多输出处理）

```cpp
class BatchNormTrainingOpConversionPattern
    : public OpConversionPattern<ttir::BatchNormTrainingOp> {
public:
  using OpConversionPattern<ttir::BatchNormTrainingOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttir::BatchNormTrainingOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LogicalResult legalityResult =
        checkBatchNormToTTNNLegality(op, adaptor, rewriter);
    if (failed(legalityResult)) {
      return legalityResult;
    }

    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());

    // 使用 rewriter.create 而不是 replaceOpWithNewOp，因为需要处理多输出
    auto batchNormTrainingOp = rewriter.create<ttnn::BatchNormTrainingOp>(
        op.getLoc(), resultType, adaptor.getOperand(),
        adaptor.getRunningMean(), adaptor.getRunningVariance(),
        adaptor.getEpsilon(), adaptor.getMomentum(),
        adaptor.getScale(), adaptor.getOffset(),
        /*memoryConfig*/ nullptr);

    // TTIR 返回 3 个结果，需要映射到 TTNN 的对应输出
    rewriter.replaceOp(op, {batchNormTrainingOp.getResult(),
                            batchNormTrainingOp.getRunningMean(),
                            batchNormTrainingOp.getRunningVar()});
    return success();
  }
};
```

### 3d. 注册模式

在 `populateTTIRToTTNNPatterns` 函数中注册：

```cpp
patterns.add<...,
             BatchNormInferenceOpConversionPattern,
             BatchNormTrainingOpConversionPattern,
             ...>(typeConverter, ctx);
```

---

## 步骤 4: StableHLO → TTIR 转换

**文件**: `lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp`

StableHLO 是来自 JAX/XLA 的标准化高层 IR，BatchNorm 在 StableHLO 中有原生定义。

### 4a. 合法性检查

```cpp
template <typename OpType, typename OpAdaptor>
static LogicalResult
checkBatchNormConversionLegality(OpType &srcOp, OpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) {
  auto inputType = mlir::cast<RankedTensorType>(adaptor.getOperand().getType());
  int64_t rank = inputType.getRank();
  uint64_t featureIndex = srcOp.getFeatureIndex();

  if (rank < 2) {
    return rewriter.notifyMatchFailure(
        srcOp, "input must have at least 2 dimensions.");
  }
  if (rank > 5) {
    return rewriter.notifyMatchFailure(
        srcOp, "input must have at most 5 dimensions.");
  }
  if (featureIndex >= static_cast<uint64_t>(rank)) {
    return rewriter.notifyMatchFailure(
        srcOp, "feature_index is out of bounds.");
  }
  return success();
}
```

### 4b. Inference 转换

```cpp
class StableHLOToBatchNormInferenceOpConversionPattern
    : public OpConversionPattern<mlir::stablehlo::BatchNormInferenceOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  LogicalResult
  matchAndRewrite(mlir::stablehlo::BatchNormInferenceOp srcOp,
                  mlir::stablehlo::BatchNormInferenceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LogicalResult legalityResult =
        checkBatchNormConversionLegality(srcOp, adaptor, rewriter);
    if (!legalityResult.succeeded()) {
      return legalityResult;
    }

    auto outputType = mlir::cast<RankedTensorType>(
        getTypeConverter()->convertType(srcOp.getResult().getType()));

    // StableHLO 的 feature_index 转换为 TTIR 的 dimension 属性
    mlir::Type integerType = mlir::IntegerType::get(getContext(), 32);
    IntegerAttr dimensionAttr =
        mlir::IntegerAttr::get(integerType, srcOp.getFeatureIndex());

    rewriter.replaceOpWithNewOp<mlir::tt::ttir::BatchNormInferenceOp>(
        srcOp, outputType,
        adaptor.getOperand(), adaptor.getScale(), adaptor.getOffset(),
        adaptor.getMean(), adaptor.getVariance(),
        adaptor.getEpsilonAttr(), dimensionAttr);

    return success();
  }
};
```

### 4c. Training 转换（带初始化）

```cpp
class StableHLOToBatchNormTrainingOpConversionPattern
    : public OpConversionPattern<mlir::stablehlo::BatchNormTrainingOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  LogicalResult
  matchAndRewrite(mlir::stablehlo::BatchNormTrainingOp srcOp,
                  mlir::stablehlo::BatchNormTrainingOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // ... 合法性检查 ...

    auto loc = srcOp.getLoc();

    // 获取多个输出类型
    auto outputType = mlir::cast<RankedTensorType>(
        getTypeConverter()->convertType(srcOp.getResult(0).getType()));
    auto meanType = mlir::cast<RankedTensorType>(
        getTypeConverter()->convertType(srcOp.getResult(1).getType()));
    auto varianceType = mlir::cast<RankedTensorType>(
        getTypeConverter()->convertType(srcOp.getResult(2).getType()));

    IntegerAttr dimensionAttr =
        mlir::IntegerAttr::get(integerType, srcOp.getFeatureIndex());
    FloatAttr momentumAttr = rewriter.getF32FloatAttr(1.0f);

    // StableHLO 没有 running_mean/running_var，需要创建初始值
    auto runningMean = rewriter.create<ttir::ZerosOp>(
        loc, meanType, llvm::to_vector_of<int32_t>(meanType.getShape()));
    auto runningVariance = rewriter.create<ttir::OnesOp>(
        loc, varianceType,
        llvm::to_vector_of<int32_t>(varianceType.getShape()));

    rewriter.replaceOpWithNewOp<mlir::tt::ttir::BatchNormTrainingOp>(
        srcOp, TypeRange{outputType, meanType, varianceType},
        adaptor.getOperand(), adaptor.getScale(), adaptor.getOffset(),
        runningMean, runningVariance,
        adaptor.getEpsilonAttr(), dimensionAttr, momentumAttr);

    return success();
  }
};
```

---

## 步骤 5: TTNN → EmitC 转换

**文件**: `lib/Conversion/TTNNToEmitC/TTNNToEmitC.cpp`

EmitC 生成可编译的 C++ 代码，参数顺序必须精确匹配 TTNN C++ API。

```cpp
class BatchNormInferenceOpConversionPattern
    : public TTNNToEmitCBaseOpConversionPattern<
          mlir::tt::ttnn::BatchNormInferenceOp> {
private:
  // TTNN 只有一个 batch_norm 函数，而 MLIR 有 Inference 和 Training 两个 op
  // 需要重命名生成的函数调用
  std::string getPrefixSearchPattern() const override {
    return "ttnn.batch_norm_inference";
  }
  std::string getPrefixSwapPattern() const override {
    return "ttnn::batch_norm";  // 实际 C++ API 名
  }

public:
  using TTNNToEmitCBaseOpConversionPattern::TTNNToEmitCBaseOpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::tt::ttnn::BatchNormInferenceOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ttnn_to_emitc::EmitCTTNNEmitter<mlir::tt::ttnn::BatchNormInferenceOp>
        emitter(srcOp, adaptor, rewriter);

    // 参数顺序必须匹配 ttnn::batch_norm C++ API 签名
    llvm::SmallVector<mlir::Attribute> args{
        emitter.emit(srcOp.getInput()),
        emitter.emit(srcOp.getRunningMean()),
        emitter.emit(srcOp.getRunningVar()),
        emitter.emit(false),                 // training = false
        emitter.emit(srcOp.getEpsilon()),
        emitter.emit(0.1f),                  // momentum（推理时不使用）
        emitter.emit(srcOp.getWeight()),
        emitter.emit(srcOp.getBias()),
        emitter.emit(/* output= */ std::nullopt),
        emitter.emit(std::nullopt) | emitter.getMemoryConfig(srcOp.getResult()),
        emitter.emit(srcOp.getComputeConfig()),
    };

    emitter.replaceOp(*this, args);
    return success();
  }
};
```

**要点**：
- `getPrefixSearchPattern` / `getPrefixSwapPattern` 用于重命名生成的函数调用
- 推理模式下 `training=false`，训练模式下 `training=true`
- `emitter.emit(std::nullopt)` 表示 C++ `std::nullopt` 参数

### 注册

在 `populateTTNNToEmitCPatterns` 中添加：

```cpp
patterns.add<...,
             BatchNormInferenceOpConversionPattern,
             BatchNormTrainingOpConversionPattern,
             ...>(typeConverter, ctx);
```

---

## 步骤 6: TTNN → EmitPy 转换

**文件**: `lib/Conversion/TTNNToEmitPy/TTNNToEmitPy.cpp`

EmitPy 生成 Python 代码，使用关键字参数。

```cpp
class BatchNormInferenceOpConversionPattern
    : public TTNNToEmitPyBaseOpConversionPattern<
          mlir::tt::ttnn::BatchNormInferenceOp> {
private:
  std::string getPrefixSearchPattern() const override {
    return "ttnn.batch_norm_inference";
  }
  std::string getPrefixSwapPattern() const override {
    return "ttnn.batch_norm";  // Python API 名
  }

public:
  using TTNNToEmitPyBaseOpConversionPattern::TTNNToEmitPyBaseOpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::tt::ttnn::BatchNormInferenceOp srcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ttnn_to_emitpy::EmitPyTTNNEmitter<mlir::tt::ttnn::BatchNormInferenceOp>
        emitter(srcOp, adaptor, rewriter);

    // EmitPy 使用关键字参数（第二个参数）
    llvm::SmallVector<mlir::Attribute> args{
        emitter.emit(srcOp.getInput()),                             // 位置参数
        emitter.emit(srcOp.getRunningMean(), "running_mean"),       // 关键字参数
        emitter.emit(srcOp.getRunningVar(), "running_var"),
        emitter.emit(false, "training"),
        emitter.emit(srcOp.getEpsilon(), "eps"),
        emitter.emit(0.1f, "momentum"),
        emitter.emit(srcOp.getWeight(), "weight"),
        emitter.emit(srcOp.getBias(), "bias"),
        emitter.emit(srcOp.getMemoryConfig() |
                         emitter.getMemoryConfig(srcOp.getResult()),
                     "memory_config"),
        emitter.emit(srcOp.getComputeConfig(), "compute_kernel_config"),
    };

    emitter.replaceOp(*this, args);
    return success();
  }
};
```

> **EmitPy 注意事项**: 在 Python 中，关键字参数必须在位置参数之后。
> 如果一个参数使用了关键字名（如 `"running_mean"`），那么它之后的所有参数也必须使用关键字名。

---

## 步骤 7: Flatbuffer 定义与序列化

### 7a. 定义 Flatbuffer 表

**文件**: `include/ttmlir/Target/TTNN/operations/normalization.fbs`

```flatbuffers
table BatchNormInferenceOp {
  input: tt.target.ttnn.TensorRef;
  running_mean: tt.target.ttnn.TensorRef;
  running_var: tt.target.ttnn.TensorRef;
  epsilon: float;
  weight: tt.target.ttnn.TensorRef;
  bias: tt.target.ttnn.TensorRef;
  memory_config: tt.target.ttnn.MemoryConfig;
  out: tt.target.ttnn.TensorRef;
  compute_config: tt.target.ttnn.DeviceComputeKernelConfig;
}

table BatchNormTrainingOp {
  input: tt.target.ttnn.TensorRef;
  running_mean: tt.target.ttnn.TensorRef;
  running_var: tt.target.ttnn.TensorRef;
  epsilon: float;
  momentum: float;
  weight: tt.target.ttnn.TensorRef;
  bias: tt.target.ttnn.TensorRef;
  memory_config: tt.target.ttnn.MemoryConfig;
  out: tt.target.ttnn.TensorRef;
  compute_config: tt.target.ttnn.DeviceComputeKernelConfig;
}
```

### 7b. 注册到 OpType 联合体

**文件**: `include/ttmlir/Target/TTNN/program.fbs`

```flatbuffers
union OpType {
  ...
  BatchNormInferenceOp,
  BatchNormTrainingOp,
  ...
}
```

> 保持字母序。

### 7c. 序列化实现

**文件**: `lib/Target/TTNN/TTNNToFlatbuffer.cpp`

```cpp
::flatbuffers::Offset<::tt::target::ttnn::BatchNormInferenceOp>
createOp(FlatbufferObjectCache &cache, BatchNormInferenceOp op) {
  auto input = cache.at<::tt::target::ttnn::TensorRef>(
      getOperandThroughDPSOps(op.getInput()));
  auto runningMean = cache.at<::tt::target::ttnn::TensorRef>(
      getOperandThroughDPSOps(op.getRunningMean()));
  auto runningVar = cache.at<::tt::target::ttnn::TensorRef>(
      getOperandThroughDPSOps(op.getRunningVar()));
  auto weight = cache.at<::tt::target::ttnn::TensorRef>(
      getOperandThroughDPSOps(op.getWeight()));
  auto bias = cache.at<::tt::target::ttnn::TensorRef>(
      getOperandThroughDPSOps(op.getBias()));

  auto output = cache.getOrCreateNoSharding(
      op.getResult(), tensorValueToFlatbuffer, std::nullopt);

  auto memoryConfig =
      op.getMemoryConfig() ? toFlatbuffer(cache, *op.getMemoryConfig()) : 0;
  auto computeConfig = toFlatbuffer(cache, op.getComputeConfig());

  return ::tt::target::ttnn::CreateBatchNormInferenceOp(
      *cache.fbb, input, runningMean, runningVar,
      op.getEpsilon().convertToFloat(), weight, bias,
      memoryConfig, output, computeConfig.value_or(0));
}
```

在 `emitTTNNOperation` 中添加调度：

```cpp
if (auto batchNormOp = dyn_cast<BatchNormInferenceOp>(op); batchNormOp) {
  return createOperation(cache, createOp(cache, batchNormOp),
                         debugString, locInfo);
}
```

---

## 步骤 8: 运行时实现

### 8a. 头文件

**文件**: `runtime/lib/ttnn/operations/normalization/batch_norm.h`

```cpp
#ifndef RUNTIME_LIB_TTNN_OPERATIONS_NORMALIZATION_BATCH_NORM_H
#define RUNTIME_LIB_TTNN_OPERATIONS_NORMALIZATION_BATCH_NORM_H

#include "tt/runtime/detail/ttnn/types/types.h"
#include "ttmlir/Target/TTNN/program_generated.h"

namespace tt::runtime::ttnn::operations::batch_norm {
void run(const ::tt::target::ttnn::BatchNormInferenceOp *op,
         ProgramContext &context);
void run(const ::tt::target::ttnn::BatchNormTrainingOp *op,
         ProgramContext &context);
} // namespace tt::runtime::ttnn::operations::batch_norm

#endif
```

### 8b. 实现

**文件**: `runtime/lib/ttnn/operations/normalization/batch_norm.cpp`

```cpp
#include "operations/normalization/batch_norm.h"
#include "tt/runtime/detail/ttnn/operations/utils.h"

namespace tt::runtime::ttnn::operations::batch_norm {

void run(const ::tt::target::ttnn::BatchNormInferenceOp *op,
         ProgramContext &context) {
  ProgramTensorPool &tensorPool = context.getTensorPool();

  const ::ttnn::Tensor &input =
      tensorPool.getTTNNTensorAndValidate(op->input());
  ::ttnn::Tensor &runningMean =
      tensorPool.getTTNNTensorAndValidate(op->running_mean());
  ::ttnn::Tensor &runningVar =
      tensorPool.getTTNNTensorAndValidate(op->running_var());
  const ::ttnn::Tensor &weight =
      tensorPool.getTTNNTensorAndValidate(op->weight());
  const ::ttnn::Tensor &bias =
      tensorPool.getTTNNTensorAndValidate(op->bias());

  float epsilon = op->epsilon();

  // 调用 TTNN 库函数
  ::ttnn::Tensor output = ::ttnn::batch_norm(
      input, runningMean, runningVar,
      /*training=*/false, epsilon, /*momentum=*/0.1f,
      weight, bias,
      /*output=*/std::nullopt,
      /*memory_config=*/std::nullopt,
      /*compute_config=*/std::nullopt);

  tensorPool.insertTTNNTensorAndValidate(op->out(), output);
}

// Training 版本类似，training=true 且使用 momentum 参数
void run(const ::tt::target::ttnn::BatchNormTrainingOp *op,
         ProgramContext &context) {
  // ... 类似实现，training=true ...
}

} // namespace tt::runtime::ttnn::operations::batch_norm
```

### 8c. CMakeLists.txt

**文件**: `runtime/lib/ttnn/operations/CMakeLists.txt`

添加源文件：
```cmake
${CMAKE_CURRENT_SOURCE_DIR}/normalization/batch_norm.cpp
```

### 8d. 程序执行器调度

**文件**: `runtime/lib/ttnn/program_executor.cpp`

```cpp
#include "operations/normalization/batch_norm.h"

// 在 switch 语句中添加：
case ::tt::target::ttnn::OpType::BatchNormInferenceOp: {
  return operations::batch_norm::run(
      op->type_as_BatchNormInferenceOp(), getContext());
}
case ::tt::target::ttnn::OpType::BatchNormTrainingOp: {
  return operations::batch_norm::run(
      op->type_as_BatchNormTrainingOp(), getContext());
}
```

### 8e. 运行时输入/输出引用

**文件**: `runtime/lib/ttnn/runtime.cpp`

```cpp
// getOpOutputRef:
case ::tt::target::ttnn::OpType::BatchNormInferenceOp: {
  tensorRef = opContext.type_as_BatchNormInferenceOp()->out();
  break;
}

// getOpInputRefs:
case ::tt::target::ttnn::OpType::BatchNormInferenceOp: {
  tensorRefs = {opContext.type_as_BatchNormInferenceOp()->input(),
                opContext.type_as_BatchNormInferenceOp()->running_mean(),
                opContext.type_as_BatchNormInferenceOp()->running_var(),
                opContext.type_as_BatchNormInferenceOp()->weight(),
                opContext.type_as_BatchNormInferenceOp()->bias()};
  break;
}
```

---

## 步骤 9: OpModel 接口

每个 TTNN 算子都**必须**实现 OpModel 接口，否则编译会失败。

**文件**: `lib/Dialect/TTNN/Interfaces/TTNNOpModelInterface.cpp`

```cpp
// 辅助结构体用于解包可选参数
struct BatchNormOptionalArgs {
  std::optional<llvm::ArrayRef<int64_t>> runningMeanShape = std::nullopt;
  std::optional<TTNNLayoutAttr> runningMeanLayout = std::nullopt;
  std::optional<llvm::ArrayRef<int64_t>> runningVarShape = std::nullopt;
  std::optional<TTNNLayoutAttr> runningVarLayout = std::nullopt;
  std::optional<llvm::ArrayRef<int64_t>> weightShape = std::nullopt;
  std::optional<TTNNLayoutAttr> weightLayout = std::nullopt;
  std::optional<llvm::ArrayRef<int64_t>> biasShape = std::nullopt;
  std::optional<TTNNLayoutAttr> biasLayout = std::nullopt;
};

template <typename BatchNormOpType>
static BatchNormOptionalArgs
unpackBatchNormOptionalArgs(const std::vector<TTNNLayoutAttr> &inputs,
                            BatchNormOpType op) {
  BatchNormOptionalArgs ret;
  if (inputs.size() == 5) {
    ret.runningMeanShape = op.getRunningMean().getType().getShape();
    ret.runningVarShape = op.getRunningVar().getType().getShape();
    ret.weightShape = op.getWeight().getType().getShape();
    ret.biasShape = op.getBias().getType().getShape();
    ret.runningMeanLayout = inputs[1];
    ret.runningVarLayout = inputs[2];
    ret.weightLayout = inputs[3];
    ret.biasLayout = inputs[4];
  }
  return ret;
}

llvm::Expected<op_model::OpConstraints>
BatchNormInferenceOp::getOpConstraints(
    const std::vector<TTNNLayoutAttr> &inputs,
    const OpConfig &opConfig) {
  // 完整实现，连接到 TTNN 图查询 API
  llvm::Expected<bool> check = detail::checkDeviceWorkerGrid(getOperation());
  if (!check) {
    return check.takeError();
  }
  // ... 调用 opConstraintsCache().getOrCompute(...) ...
}
```

> 如果暂不实现完整的 OpModel，可以使用 stub：
> ```cpp
> llvm::Expected<op_model::OpConstraints>
> YourOp::getOpConstraints(...) {
>   return issueErrorForGetOpConstraints(
>       getOperation(), detail::ReasonForLackOfSupport::MissingMetalDefinition);
> }
> ```

---

## 步骤 10: TTIRBuilder 与 Golden 函数

### 10a. Builder 方法

**文件**: `tools/builder/ttir/ttir_builder.py`

```python
@tag(ttir.BatchNormInferenceOp)
def batch_norm_inference(
    self,
    in0: Operand,
    scale: Operand,
    offset: Operand,
    mean: Operand,
    variance: Operand,
    epsilon: float = 1e-5,
    dimension: int = 1,
    output_type: Optional[torch.dtype] = None,
    loc: Optional[str] = None,
    unit_attrs: Optional[List[str]] = None,
) -> OpResult:
    ttir_op = self.get_opview_from_method(TTIRBuilder.batch_norm_inference)
    epsilon_attr = FloatAttr.get_f32(epsilon)
    # I32Attr 在 tablegen 中 → IntegerType.get_signless(32) 在 Python 中
    dimension_attr = IntegerAttr.get(IntegerType.get_signless(32), dimension)

    # 计算 golden 输出
    input0 = self._get_golden_tensor(in0)
    scale0 = self._get_golden_tensor(scale)
    offset0 = self._get_golden_tensor(offset)
    mean0 = self._get_golden_tensor(mean)
    variance0 = self._get_golden_tensor(variance)
    op_golden_function = get_golden_function(ttir_op)
    golden_output = op_golden_function(
        input0, scale0, offset0, mean0, variance0,
        epsilon_attr, dimension_attr, mlir_output_type,
    )

    result = self._create_ranked_tensor_type(golden_output.shape, mlir_output_type)
    loc = Location.name(loc) if loc else self._get_location()

    op = ttir_op(result, in0, scale, offset, mean, variance,
                 epsilon_attr, dimension_attr, loc=loc)
    op_result = op.result

    if unit_attrs is not None:
        for attr_name in unit_attrs:
            op.operation.attributes[attr_name] = UnitAttr.get(self._ctx)

    self._set_golden_tensor(op_result, golden_output)
    return op_result
```

> **属性类型映射注意事项**：
> - `I32Attr` → `IntegerType.get_signless(32)` （无符号标记）
> - `SI32Attr` → `IntegerType.get_signed(32)` （有符号）
> - `F32Attr` → `FloatAttr.get_f32(value)`
> 使用错误的类型会导致 pass manager 拒绝该操作。

### 10b. Golden 函数

**文件**: `tools/golden/mapping.py`

```python
def ttir_batch_norm_inference_golden(
    input_tensor: GoldenMapTensor,
    scale: GoldenMapTensor,
    offset: GoldenMapTensor,
    mean: GoldenMapTensor,
    variance: GoldenMapTensor,
    epsilon_attr: FloatAttr,
    dimension_attr: IntegerAttr,
    output_type_mlir: Type,
) -> GoldenMapTensor:
    epsilon = unpack_mlir_attr(epsilon_attr)
    dim = unpack_mlir_attr(dimension_attr)
    output_dtype = mlir_type_to_torch_dtype(output_type_mlir)

    # 将通道维度转置到 dim=1（PyTorch batch_norm 要求）
    perm = list(range(input_tensor.ndim))
    perm[1], perm[dim] = perm[dim], perm[1]
    cloned_tensor = input_tensor.clone()
    permuted_tensor = cloned_tensor.permute(perm)

    result = torch.nn.functional.batch_norm(
        permuted_tensor,
        running_mean=mean,
        running_var=variance,
        weight=scale,
        bias=offset,
        training=False,
        eps=epsilon,
    )

    # 还原维度顺序
    inv_perm = [perm.index(i) for i in range(len(perm))]
    result = result.permute(inv_perm)
    return result.to(output_dtype)
```

> **GoldenMapTensor 限制**: `GoldenMapTensor` 不支持 Python 算术运算符（`*`, `+`, `-`），
> 必须使用 `torch.mul()`, `torch.add()`, `torch.sub()` 等函数。

### 注册 Golden 函数

```python
# 在 TTIR golden 映射字典中添加
TTIR_GOLDEN_MAP = {
    ...
    ttir.BatchNormInferenceOp: ttir_batch_norm_inference_golden,
    ttir.BatchNormTrainingOp: ttir_batch_norm_training_golden,
    ...
}
```

---

## 步骤 11: 测试

### 11a. TTIR → TTNN 转换测试

**文件**: `test/ttmlir/Dialect/TTNN/batch_norm/simple_batch_norm.mlir`

```mlir
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

module {
  func.func @batch_norm_inference(
      %arg0: tensor<8x16x32x32xbf16>,
      %arg1: tensor<16xbf16>,
      %arg2: tensor<16xbf16>,
      %arg3: tensor<16xbf16>,
      %arg4: tensor<16xbf16>
  ) -> tensor<8x16x32x32xbf16> {
    // CHECK: "ttnn.batch_norm_inference"
    %1 = "ttir.batch_norm_inference"(%arg0, %arg1, %arg2, %arg3, %arg4)
        <{epsilon = 1.000000e-05 : f32, dimension = 1 : i32}>
        : (tensor<8x16x32x32xbf16>, tensor<16xbf16>, tensor<16xbf16>,
           tensor<16xbf16>, tensor<16xbf16>) -> tensor<8x16x32x32xbf16>
    return %1 : tensor<8x16x32x32xbf16>
  }
}
```

**运行**: `llvm-lit test/ttmlir/Dialect/TTNN/batch_norm/simple_batch_norm.mlir`

### 11b. EmitC 测试

**文件**: `test/ttmlir/EmitC/TTNN/batch_norm/batch_norm.mlir`

```mlir
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline="system-desc-path=%system_desc_path%" \
// RUN:   -o %t.mlir %s
// RUN: ttmlir-translate --ttnn-to-flatbuffer -o %basename_t.ttnn %t.mlir
// RUN: ttmlir-opt --ttnn-to-emitc-device-pipeline -o %t2.mlir %t.mlir
// RUN: ttmlir-translate --mlir-to-cpp -o %basename_t.cpp %t2.mlir
```

### 11c. Python Golden 测试

**文件**: `test/python/golden/ttir_ops/normalization/test_normalization.py`

```python
@pytest.mark.parametrize(
    "shape", [(8, 16, 32, 32)],
    ids=["8x16x32x32"],
)
@pytest.mark.parametrize("target", ["ttnn", "ttmetal", "emitpy", "emitc"])
def test_batch_norm_inference(shape, target, request, device):
    def module(builder: TTIRBuilder):
        num_features = shape[1]

        @builder.func(
            [shape, (num_features,), (num_features,),
             (num_features,), (num_features,)],
            [torch.bfloat16] * 5,
        )
        def batch_norm_inf(in0, scale, offset, mean, variance, builder):
            return builder.batch_norm_inference(
                in0, scale, offset, mean, variance,
                epsilon=1e-5, dimension=1,
            )

    compile_and_execute_ttir(module, test_base=request.node.name, target=target)
```

### 11d. StableHLO 转换测试

**文件**: `test/ttmlir/Conversion/StableHLOToTTIR/batch_norm_inference_op.mlir`

```mlir
// RUN: ttmlir-opt --stablehlo-to-ttir-pipeline %s | FileCheck %s

module {
  func.func @test_batch_norm_inference(
      %input: tensor<8x16x32x32xf32>,
      %scale: tensor<16xf32>,
      %offset: tensor<16xf32>,
      %mean: tensor<16xf32>,
      %variance: tensor<16xf32>
  ) -> tensor<8x16x32x32xf32> {
    // CHECK: "ttir.batch_norm_inference"
    %0 = "stablehlo.batch_norm_inference"(%input, %scale, %offset, %mean, %variance)
        {epsilon = 1.000000e-05 : f32, feature_index = 1 : i64}
        : (tensor<8x16x32x32xf32>, tensor<16xf32>, tensor<16xf32>,
           tensor<16xf32>, tensor<16xf32>) -> tensor<8x16x32x32xf32>
    return %0 : tensor<8x16x32x32xf32>
  }
}
```

---

## 步骤 12: TTIR 分解（BatchNorm 特有）

BatchNorm 有一个独特的特性：它在 TTIR 层可以被**分解**为更简单的算子组合。
这是因为 TTNN 的 batch_norm 只支持 4D NCHW 格式的输入（dimension=1），
而 TTIR 支持任意 dimension 和 2D-5D 输入。

**文件**: `lib/Conversion/TTIRToTTIRDecomposition/TTIRToTTIRDecomposition.cpp`

### 分解策略

```
TTIR BatchNormInference (任意 dimension, 2D-5D)
  │
  ├─ normalizeToNCHW()  ──  将输入 permute/reshape 为 4D NCHW
  │      │
  │      ├─ 如果 dimension != 1: permute 通道维度到 dim=1
  │      ├─ 如果 rank == 5: reshape 为 4D
  │      ├─ 如果 rank < 4: 补充维度到 4D
  │
  ├─ getBatchNorm4DTensor()  ──  将 scale/offset/mean/var 从 1D reshape 为 4D [1,C,1,1]
  │
  ├─ 替换为 TTNN BatchNormInferenceOp (4D NCHW)
  │
  └─ denormalizeFromNCHW()  ──  还原到原始形状
```

关键辅助函数：

```cpp
// 将任意输入规范化为 NCHW 格式
static std::pair<mlir::Value, llvm::SmallVector<int64_t>>
normalizeToNCHW(mlir::Value input, uint64_t featureIndex,
                ConversionPatternRewriter &rewriter, mlir::Location loc) {
  // 1. 如果 featureIndex != 1，permute 通道维度到 dim=1
  // 2. 如果 rank == 5，reshape 为 4D (合并最后两个空间维度)
  // 3. 如果 rank < 4，padding 到 4D
}

// 将 1D 参数 reshape 为 4D [1, C, 1, 1]
static mlir::Value getBatchNorm4DTensor(PatternRewriter &rewriter,
                                        Location loc,
                                        mlir::Value batchNormInput) {
  auto inputType = mlir::cast<RankedTensorType>(batchNormInput.getType());
  if (inputType.getRank() == 4) return batchNormInput;

  auto newShape = SmallVector<int64_t>{1, inputType.getDimSize(0), 1, 1};
  // ... reshape ...
}

// 从 NCHW 还原到原始格式
static mlir::Value denormalizeFromNCHW(mlir::Value output,
                                       ArrayRef<int64_t> originalShape, ...);
```

---

## 验证方法

### 1. 构建

```bash
source env/activate
cmake -G Ninja -B build -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build
```

### 2. 代码风格检查

```bash
pre-commit run --all-files
```

### 3. 编译器测试

```bash
# 运行所有编译器测试
cmake --build build --target check-ttmlir

# 运行单个测试
llvm-lit test/ttmlir/Dialect/TTNN/batch_norm/simple_batch_norm.mlir
```

### 4. Python 测试

```bash
# 先生成系统描述
ttrt query --save-artifacts
export SYSTEM_DESC_PATH=$(pwd)/ttrt-artifacts/system_desc.ttsys

# 运行 Python 测试
pytest test/python/golden -k "batch_norm"
```

### 5. 使用 Review 工具进行审查

```bash
python .claude/skills/add-op/review/generate_review.py \
  --op-name batch_norm_inference \
  --ttnn-test-dir test/ttmlir/Dialect/TTNN/batch_norm/ \
  --emitc-test-dir test/ttmlir/EmitC/TTNN/batch_norm/ \
  --pytest-filter batch_norm \
  --emitpy-input test/ttmlir/Dialect/TTNN/batch_norm/simple_batch_norm.mlir \
  --emitc-input test/ttmlir/Dialect/TTNN/batch_norm/simple_batch_norm.mlir
```

访问 `http://localhost:3118` 查看审查页面。

---

## 完整文件清单

以下是 BatchNorm 算子涉及的所有文件：

### 方言定义
| 文件 | 说明 |
|------|------|
| `include/ttmlir/Dialect/TTIR/IR/TTIROps.td` | TTIR 算子定义 |
| `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td` | TTNN 算子定义 |
| `lib/Dialect/TTIR/IR/TTIROps.cpp` | TTIR 验证器 |
| `lib/Dialect/TTNN/IR/TTNNOps.cpp` | TTNN 验证器 |

### 转换 Pass
| 文件 | 说明 |
|------|------|
| `lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp` | StableHLO → TTIR |
| `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp` | TTIR → TTNN |
| `lib/Conversion/TTIRToTTIRDecomposition/TTIRToTTIRDecomposition.cpp` | TTIR 分解 |
| `lib/Conversion/TTNNToEmitC/TTNNToEmitC.cpp` | TTNN → EmitC |
| `lib/Conversion/TTNNToEmitPy/TTNNToEmitPy.cpp` | TTNN → EmitPy |

### Flatbuffer 与序列化
| 文件 | 说明 |
|------|------|
| `include/ttmlir/Target/TTNN/operations/normalization.fbs` | Flatbuffer 表定义 |
| `include/ttmlir/Target/TTNN/program.fbs` | OpType 联合体 |
| `lib/Target/TTNN/TTNNToFlatbuffer.cpp` | 序列化实现 |

### 运行时
| 文件 | 说明 |
|------|------|
| `runtime/lib/ttnn/operations/normalization/batch_norm.h` | 运行时头文件 |
| `runtime/lib/ttnn/operations/normalization/batch_norm.cpp` | 运行时实现 |
| `runtime/lib/ttnn/operations/CMakeLists.txt` | CMake 注册 |
| `runtime/lib/ttnn/program_executor.cpp` | 调度入口 |
| `runtime/lib/ttnn/runtime.cpp` | 输入/输出引用 |

### OpModel
| 文件 | 说明 |
|------|------|
| `include/ttmlir/OpModel/TTNN/TTNNOpModel.h` | OpModel 声明 |
| `lib/OpModel/TTNN/TTNNOpModel.cpp` | OpModel 实现 |
| `lib/Dialect/TTNN/Interfaces/TTNNOpModelInterface.cpp` | OpModel 接口（**必须实现**）|

### Builder 与 Golden
| 文件 | 说明 |
|------|------|
| `tools/builder/ttir/ttir_builder.py` | TTIRBuilder 方法 (`@tag`, `@parse`, `@split`) |
| `tools/golden/mapping.py` | Golden 函数与注册 |

### 测试
| 文件 | 说明 |
|------|------|
| `test/ttmlir/Dialect/TTNN/batch_norm/` | TTIR → TTNN 转换测试 |
| `test/ttmlir/EmitC/TTNN/batch_norm/` | EmitC 测试 |
| `test/ttmlir/Conversion/StableHLOToTTIR/` | StableHLO 转换测试 |
| `test/python/golden/ttir_ops/normalization/` | Python Golden 测试 |
| `test/unittests/OpModel/TTNN/` | OpModel 单元测试 |

---

## 总结

添加一个端到端的算子需要修改 **15-30 个文件**，横跨编译器的多个层级。关键要点：

1. **从 TTNN C++ API 开始**：TTNN 定义是 C++ API 的精确映射
2. **TTIR 保持设备无关**：不包含 memory_config 等设备参数
3. **验证器分层**：TTIR 验证数学语义，TTNN 验证设备约束
4. **pattern 中不要使用 `emitOpError()`**：使用 `rewriter.notifyMatchFailure()`
5. **OpModel 接口必须实现**：即使只是 stub，否则链接会失败
6. **Golden 函数参数顺序必须匹配**：与 builder 调用的顺序一致
7. **EmitPy 关键字参数顺序**：关键字参数后不能有位置参数
8. **持续验证**：每一步完成后都应运行相关测试确认正确性
