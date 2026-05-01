# Swish / Swish_Beta 算子添加对话整理

> 说明：本文档整理了本页对话中的关键结论、实施方案、补丁蓝图、验证建议与最终可交付产出。

## 1. 目标与背景

- 用户目标：梳理仓库支持的算子、给出新增算子练手建议，并以 **swish** 为例输出端到端新增教程。
- 关键澄清：仓库中已存在 `silu`（即常见定义的 swish：`x * sigmoid(x)`），因此建议以 `swish_beta`（`x * sigmoid(beta*x)`）作为新增变体进行练手与落地。

## 2. 仓库支持算子与范围认知

- 对话中基于 `TTNNOps.td` 进行了算子清点（TTNN ODS 层）。
- 明确“已定义算子”与“端到端后端完全支持”并不总是等价，需结合 lowering/runtime/测试路径确认。

## 3. 端到端新增算子流程（以 swish_beta 为模板）

对话形成了统一的 9 步主线：

1. **TTIR 定义**：在 `TTIROps.td` 新增 `TTIR_SwishBetaOp`。
2. **TTNN 定义**：在 `TTNNOps.td` 新增 `TTNN_SwishBetaOp`。
3. **TTIR->TTNN 转换**：在 `TTIRToTTNN.cpp` 注册 pattern。
4. **TTNN OpModel**：补充 `getOpConstraints/getOpRuntime`（先复用 unary helper）。
5. **TTNN->EmitC**：注册 EmitC 转换 pattern。
6. **Flatbuffer Schema + 序列化**：扩展 `EltwiseUnaryOpType` 与 `TTNNToFlatbuffer.cpp` 分发。
7. **Runtime 执行**：在 unary runtime switch 新增 `SwishBeta` 分支。
8. **Dialect/Compiler 测试**：新增正向与负向 mlir 测试。
9. **Silicon/EmitC 测试**：补齐端到端执行路径。

## 4. 已产出的“最小可合入补丁蓝图”要点

对话中给出了可直接粘贴的首批补丁草稿，覆盖以下文件类型：

- Dialect ODS：TTIR/TTNN
- Conversion：TTIRToTTNN、TTNNToEmitC
- OpModel Interface：TTNN
- Flatbuffer：`eltwise.fbs` + `TTNNToFlatbuffer.cpp`
- Runtime：`runtime/lib/ttnn/operations/eltwise/unary/unary.cpp`
- Tests：Dialect/EmitC/Silicon 路径

## 5. Verifier 方案（重点）

用户追加要求后，对话收敛为：

- **TTIR 添加 verifier**：检查 `beta` 非 NaN、非 Inf，并增加阈值限制（如 `abs(beta) <= 10`）。
- **TTNN 同步 verifier**：防止绕过 TTIR 直接构造 TTNN op 时漏检。
- **负测**：覆盖 NaN / Inf / 超阈值三类失败场景。

## 6. 测试与构建建议

建议执行顺序：

1. `source env/activate`
2. `cmake -G Ninja -B build -DCMAKE_CXX_COMPILER_LAUNCHER=ccache`
3. `cmake --build build`
4. `llvm-lit` 先跑新增的 swish_beta 局部测试
5. `cmake --build build --target check-ttmlir`
6. `pre-commit run --all-files`

## 7. 当前对话产出状态（客观）

- 已完成：方案、蓝图、草稿代码、测试模板、验证步骤、项目简述。
- 尚未完成：在仓库中真实落库并跑编译/测试（即尚无该功能代码合并结果）。

## 8. 可直接复用的项目简述（一句话）

> 新增 `swish_beta` 算子并打通 TTIR/TTNN 定义、转换、序列化、Runtime 与测试链路，同时在 TTIR/TTNN 双侧加入参数鲁棒性校验（NaN/Inf/阈值），以最小改动复用现有 unary-with-float-parameter 模式实现可维护落地。

---

## 下载说明

该整理文档已保存为：

- `docs/swish_operator_conversation_summary.md`

你可以直接在仓库中打开或下载该文件。
