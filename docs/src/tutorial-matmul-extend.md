# Tutorial: Extending the Matmul Op — Adding Attributes, Verify Logic, and Tests

This tutorial walks through the process of extending the existing `matmul` operator in tt-mlir.
Specifically, it covers:

1. **Adding a new attribute** to an existing op (both TTIR and TTNN dialects)
2. **Adding new verification logic** to validate the attribute
3. **Updating the TTIR → TTNN conversion** to pass through the new attribute
4. **Writing positive and negative tests** for the new attribute

We use a hypothetical `alpha` attribute (a float scaling factor applied to the matmul result) as
the running example:

```
result = alpha * (A @ B)
```

> **Note:** This tutorial focuses on the dialect definition, verifier, conversion, and test layers.
> For the full end-to-end guide (including flatbuffer schema, runtime, EmitC/EmitPy, OpModel, and
> builder), see [Adding an Op](adding-an-op.md) and the
> `.claude/skills/add-op/SKILL.md` reference.

---

## Prerequisites

Before starting, make sure you can build and test the project:

```bash
source env/activate
cmake -G Ninja -B build -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build
cmake --build build --target check-ttmlir
```

---

## Step 1: Understand the Existing Matmul Op

Before making changes, let's review the current matmul definition.

### TTIR Dialect (device-agnostic)

**File:** `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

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

Key observations:
- **Base class:** `TTIR_NamedOp` (for non-elementwise, non-DPS ops).
- **Inputs:** Two ranked tensors `$a` and `$b`.
- **Attributes:** `transpose_a` and `transpose_b`, both boolean with default `false`.
- **Verifier:** Enabled (`hasVerifier = 1`), implemented in `lib/Dialect/TTIR/IR/TTIROps.cpp`.

### TTNN Dialect (device-specific)

**File:** `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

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

The TTNN version has additional device-specific attributes (`matmul_program_config`, `activation`,
`compute_config`) that the TTIR version omits.

### Existing Verifier

**File:** `lib/Dialect/TTIR/IR/TTIROps.cpp`

The existing `MatmulOp::verify()` checks:
1. Both inputs are at least 1D tensors.
2. Inner dimensions are compatible (after optional transpose).
3. Batch dimensions are broadcast-compatible.
4. Output shape matches the expected shape.

---

## Step 2: Add a New Attribute to the TTIR Definition

Let's add an `alpha` attribute — a floating-point scaling factor with default value `1.0`.

### 2a. Update the Tablegen Definition

**File:** `include/ttmlir/Dialect/TTIR/IR/TTIROps.td`

Find the `TTIR_MatmulOp` definition and add the new attribute to the `arguments` list:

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

**What's happening here:**
- `DefaultValuedAttr<F32Attr, "1.0">:$alpha` adds a 32-bit float attribute named `alpha` with
  default value `1.0`.
- This automatically generates accessor methods: `getAlpha()` returns the `FloatAttr`, and
  `getAlphaAttr()` returns the raw attribute.
- Common attribute types:
  - `BoolAttr` — boolean (`true`/`false`)
  - `F32Attr` — 32-bit float
  - `SI32Attr` — signed 32-bit integer
  - `I64Attr` — 64-bit integer
  - `StrAttr` — string
  - `DenseI64ArrayAttr` — array of 64-bit integers
  - `OptionalAttr<...>` — optional (may be absent)
  - `DefaultValuedAttr<Type, "default">` — has a default value

### 2b. Rebuild to Generate Accessors

After modifying the `.td` file, rebuild:

```bash
source env/activate
cmake --build build
```

The tablegen compiler will generate C++ accessor methods (`getAlpha()`, `setAlpha()`, etc.)
automatically.

---

## Step 3: Add Verification Logic for the New Attribute

### 3a. TTIR Verifier

**File:** `lib/Dialect/TTIR/IR/TTIROps.cpp`

Find `MatmulOp::verify()` and add validation for the `alpha` attribute. In this example, we
require `alpha` to be a positive, finite number:

```cpp
::mlir::LogicalResult mlir::tt::ttir::MatmulOp::verify() {
  ::mlir::RankedTensorType inputAType = getA().getType();
  ::mlir::RankedTensorType inputBType = getB().getType();
  ::mlir::RankedTensorType outputType = getType();

  // ---- New: Verify alpha attribute ----
  float alpha = getAlpha().convertToFloat();
  if (alpha == 0.0f) {
    return emitOpError("alpha must be non-zero");
  }
  if (std::isinf(alpha) || std::isnan(alpha)) {
    return emitOpError("alpha must be a finite number");
  }
  // ---- End new verification ----

  // ...existing shape verification logic remains unchanged...

  return success();
}
```

**Important guidelines for verifier code:**
- Use `emitOpError("message")` to report errors — it automatically includes the op name.
- Return `emitOpError(...)` directly (it returns `failure()`).
- Place attribute validation early, before shape checks.
- **NEVER** use `emitOpError()` inside a pattern rewriter. In a verifier (like here), it is
  correct. Inside a rewrite pattern, use `rewriter.notifyMatchFailure()` instead.

### 3b. TTNN Verifier (if needed)

**File:** `lib/Dialect/TTNN/IR/TTNNOps.cpp`

If the TTNN version also has the `alpha` attribute, add the same validation in
`ttnn::MatmulOp::verify()`. The TTNN verifier may additionally enforce device-specific constraints.

---

## Step 4: Add the Attribute to the TTNN Dialect

### 4a. Update TTNN Tablegen

**File:** `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td`

Add the `alpha` attribute:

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

## Step 5: Update the TTIR → TTNN Conversion

**File:** `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp`

The conversion pattern must pass the new attribute through:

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
        adaptor.getAlpha(),            // <-- pass the new attribute
        /*matmul_program_config=*/nullptr,
        /*activation=*/nullptr);   // nullptr for OptionalAttr means "absent"

    if (auto attr = op->getAttr("ttcore.weight_dtype")) {
      newOp->setAttr("ttcore.weight_dtype", attr);
    }
    return success();
  }
};
```

**Key points:**
- The argument order in `replaceOpWithNewOp` must match the `arguments` list in the TTNN
  tablegen definition.
- Use `adaptor.getAlpha()` to access the attribute value from the source (TTIR) op.

---

## Step 6: Write Positive Tests

### 6a. Basic Conversion Test

Create or update the test file:

**File:** `test/ttmlir/Dialect/TTNN/matmul/simple_matmul.mlir`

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

### 6b. Test with the New Attribute

Add test cases that exercise the new `alpha` attribute:

**File:** `test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir`

```mlir
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

// Test: alpha with default value (should work without specifying alpha).
module {
  func.func @matmul_default_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    %0 = "ttir.matmul"(%arg0, %arg1) : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// Test: alpha with explicit positive value.
module {
  func.func @matmul_positive_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    // CHECK-SAME: alpha = 2.000000e+00
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 2.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// Test: alpha with negative value (valid — alpha must be non-zero and finite, but can be negative).
module {
  func.func @matmul_negative_alpha(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: "ttnn.matmul"
    // CHECK-SAME: alpha = -1.000000e+00
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = -1.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// Test: alpha combined with transpose attributes.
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

**Test patterns explained:**

- `// RUN:` lines define the test commands.
  - `ttmlir-opt --ttir-to-ttnn-backend-pipeline` runs the full TTIR → TTNN conversion pipeline.
  - `FileCheck` verifies the output matches the expected patterns.
- `// CHECK:` matches a line in the output.
- `// CHECK-SAME:` matches on the same line as the previous CHECK.
- `// -----` separates multiple modules in a single file (requires `--split-input-file`).
- `<{alpha = 2.0 : f32}>` is the MLIR syntax for setting an op attribute.

---

## Step 7: Write Negative Tests

Negative tests verify that invalid inputs are rejected with the correct error message.

**File:** `test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir`

```mlir
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s
// Negative tests for matmul alpha attribute.

// Test: alpha = 0 should be rejected.
module {
  func.func @matmul_alpha_zero(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: error: 'ttir.matmul' op alpha must be non-zero
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 0.0 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}

// -----

// Test: alpha = infinity should be rejected.
// Note: 0x7F800000 is the IEEE 754 hex representation of positive infinity for f32.
module {
  func.func @matmul_alpha_inf(%arg0: tensor<64x128xbf16>, %arg1: tensor<128x96xbf16>) -> tensor<64x96xbf16> {
    // CHECK: error: 'ttir.matmul' op alpha must be a finite number
    %0 = "ttir.matmul"(%arg0, %arg1) <{alpha = 0x7F800000 : f32}> : (tensor<64x128xbf16>, tensor<128x96xbf16>) -> tensor<64x96xbf16>
    return %0 : tensor<64x96xbf16>
  }
}
```

**Negative test patterns explained:**

- `// RUN: not ttmlir-opt ...` — The `not` prefix expects the command to **fail**.
- `--split-input-file` allows multiple modules separated by `// -----`.
- `// CHECK: error: 'ttir.matmul' op ...` — Verifies the exact error message.
- The error message format is `'<dialect>.<op_name>' op <your message>`, which is automatically
  formatted by `emitOpError()`.

---

## Step 8: Run and Validate Tests

### Run all matmul-related lit tests:

```bash
source env/activate

# Run specific test files:
llvm-lit test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir
llvm-lit test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir

# Run all matmul tests in the directory:
llvm-lit test/ttmlir/Dialect/TTIR/matmul/
llvm-lit test/ttmlir/Dialect/TTNN/matmul/

# Run all compiler tests (comprehensive):
cmake --build build --target check-ttmlir
```

### Lint your changes:

```bash
source env/activate
pre-commit run --all-files
```

---

## Summary of Files Changed

| File | Change |
|------|--------|
| `include/ttmlir/Dialect/TTIR/IR/TTIROps.td` | Add `alpha` attribute to `TTIR_MatmulOp` |
| `include/ttmlir/Dialect/TTNN/IR/TTNNOps.td` | Add `alpha` attribute to `TTNN_MatmulOp` |
| `lib/Dialect/TTIR/IR/TTIROps.cpp` | Add alpha validation in `MatmulOp::verify()` |
| `lib/Dialect/TTNN/IR/TTNNOps.cpp` | Add alpha validation in `MatmulOp::verify()` |
| `lib/Conversion/TTIRToTTNN/TTIRToTTNN.cpp` | Pass `alpha` through in conversion pattern |
| `test/ttmlir/Dialect/TTNN/matmul/matmul_alpha_positive.mlir` | Positive tests |
| `test/ttmlir/Dialect/TTIR/matmul/matmul_alpha_negative.mlir` | Negative tests |

---

## Common Patterns and Tips

### Attribute Types Reference

| Tablegen Type | C++ Accessor Type | MLIR Syntax |
|---------------|-------------------|-------------|
| `BoolAttr` | `bool` | `true` / `false` |
| `F32Attr` | `APFloat` | `1.0 : f32` |
| `SI32Attr` | `int32_t` (signed) | `42 : si32` |
| `I64Attr` | `int64_t` | `42 : i64` |
| `StrAttr` | `StringRef` | `"hello"` |
| `DenseI64ArrayAttr` | `DenseI64ArrayAttr` | `array<i64: 1, 2, 3>` |
| `DefaultValuedAttr<T, "v">` | Same as T | omitted → uses default |
| `OptionalAttr<T>` | T (nullable) | omitted → `nullptr` |

### Verifier Error Patterns

```cpp
// Simple error:
return emitOpError("dimension must be positive");
// Output: error: 'ttir.matmul' op dimension must be positive

// Error with dynamic values:
return emitOpError("expected dimension ")
       << expected << " but got " << actual;
// Output: error: 'ttir.matmul' op expected dimension 4 but got 3

// Success:
return success();
```

### Test RUN Line Patterns

```mlir
// Positive test (expects success):
// RUN: ttmlir-opt --ttir-to-ttnn-backend-pipeline -o %t %s
// RUN: FileCheck %s --input-file=%t

// Negative test (expects failure):
// RUN: not ttmlir-opt --split-input-file %s 2>&1 | FileCheck %s

// Verifier-only test (no pipeline, just parse + verify):
// RUN: not ttmlir-opt %s 2>&1 | FileCheck %s
```

### Beyond This Tutorial

To complete the full end-to-end integration of a new attribute, you would also need to update:

1. **EmitC/EmitPy conversions** — Pass the attribute through to the generated C++/Python code.
2. **Flatbuffer schema** — Add the field to the flatbuffer table.
3. **Flatbuffer serialization** — Serialize/deserialize the attribute.
4. **Runtime** — Use the attribute value when invoking the TTNN library function.
5. **OpModel** — Include the attribute in constraint/runtime queries.
6. **TTIRBuilder** — Expose the attribute as a Python builder parameter.
7. **Golden functions** — Include the attribute in reference implementations.

See [Adding an Op](adding-an-op.md) and `.claude/skills/add-op/SKILL.md` for the full workflow.
