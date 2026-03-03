# Training Components Architecture

**Date:** 2025-11-06
**Author:** Salih (with Claude Code assistance)
**Status:** Complete - MSE Loss & SGD Optimizer Implemented

---

## Table of Contents

1. [Overview](#overview)
2. [MSE Loss Function](#mse-loss-function)
3. [SGD Optimizer](#sgd-optimizer)
4. [Integration Strategy](#integration-strategy)
5. [Resource Usage](#resource-usage)
6. [Testing Results](#testing-results)

---

## Overview

This document describes the training components implemented for on-FPGA neural network training:

- **MSE Loss Function** - Computes loss and gradients for regression tasks
- **SGD Optimizer** - Updates parameters using stochastic gradient descent

### Design Philosophy

1. **Streaming Architecture** - Process one sample/parameter at a time (minimal storage)
2. **Fixed-Point Arithmetic** - All computations use configurable fixed-point precision
3. **Modularity** - Each component is independent and testable
4. **PyTorch Validation** - All components validated against PyTorch autograd

---

## MSE Loss Function

### Mathematical Foundation

**Forward Pass (Loss Computation):**

```
MSE = Σ(prediction[i] - target[i])²

For N outputs: MSE = (pred[0] - target[0])² + (pred[1] - target[1])² + ...
```

**Backward Pass (Gradient Computation):**

```
∂Loss/∂prediction[i] = 2 × (prediction[i] - target[i])
```

### Architecture

**File:** `mse_loss.vhd`

#### State Machine

```
IDLE → COMPUTING → LOSS_READY → GRAD_READY → DONE → IDLE
```

**State Descriptions:**

- **IDLE**: Waiting for input (`compute_valid='1'`)
- **COMPUTING**: Iterate through outputs, computing squared errors and gradients
- **LOSS_READY**: Output total loss value
- **GRAD_READY**: Output gradient vector
- **DONE**: Hold outputs for one cycle

#### Key Signals

**Inputs:**
- `prediction_vector`: Predictions from network (NUM_OUTPUTS × DATA_WIDTH bits)
- `target_vector`: Ground truth targets (NUM_OUTPUTS × DATA_WIDTH bits)
- `compute_valid`: Start computation trigger

**Outputs:**
- `loss_value`: Total MSE loss (LOSS_WIDTH bits, higher precision)
- `loss_valid`: Loss ready signal
- `grad_prediction_vector`: Gradients w.r.t. predictions (NUM_OUTPUTS × DATA_WIDTH bits)
- `grad_valid`: Gradients ready signal

#### Fixed-Point Arithmetic

**Configuration:**
```vhdl
DATA_WIDTH      => 16   -- Input/output data width
LOSS_WIDTH      => 32   -- Loss accumulator (needs more bits)
DATA_FRAC_BITS  => 4    -- Fractional bits in data
LOSS_FRAC_BITS  => 8    -- Fractional bits in loss (higher precision)
```

**Computation Details:**

1. **Error Calculation:**
   ```vhdl
   error = prediction - target  -- Q12.4 format
   ```

2. **Squared Error:**
   ```vhdl
   squared = error × error  -- Q24.8 format (fractional bits double)
   ```

3. **Fractional Bit Scaling:**
   ```vhdl
   -- Convert from Q24.8 to Q24.8 (LOSS_FRAC_BITS=8)
   scaled_loss = shift_right(squared, 2×DATA_FRAC_BITS - LOSS_FRAC_BITS)
                = shift_right(squared, 8 - 8) = squared
   ```

4. **Gradient Calculation:**
   ```vhdl
   gradient = shift_left(error, 1)  -- Multiply by 2
   ```

#### Performance

- **Latency**: `NUM_OUTPUTS + 3` clock cycles
  - Example: 2 outputs → 5 cycles total
- **Throughput**: One loss computation per `NUM_OUTPUTS + 3` cycles
- **Resource Usage**:
  - 0 DSP slices (only addition/subtraction)
  - ~200 LUTs (control + arithmetic)
  - ~100 FFs (state machine + registers)

### Testing Results

**File:** `tests/test_mse_loss.py`

| Test | Description | Result |
|------|-------------|--------|
| `test_mse_loss_basic` | Basic loss and gradient computation | ✅ PASS (0.000 error) |
| `test_mse_loss_zero_error` | Perfect predictions (zero loss) | ✅ PASS (0.000 error) |
| `test_mse_loss_pytorch_validation` | 4 random test cases vs PyTorch | ✅ PASS (0.000 error) |
| `test_mse_loss_back_to_back` | Sequential computations | ✅ PASS |

**Accuracy:** Perfect match with PyTorch (0.000 error) across all tests!

---

## SGD Optimizer

### Mathematical Foundation

**Vanilla SGD Update Rule:**

```
weight_new = weight_old - learning_rate × gradient
```

Where:
- `weight_old`: Current parameter value
- `gradient`: Gradient from backpropagation (∂Loss/∂weight)
- `learning_rate`: Step size (typically 0.01 - 0.1)

### Architecture

**File:** `sgd_optimizer.vhd`

#### State Machine

```
IDLE → MULTIPLY → SCALE → UPDATE → OUTPUT → IDLE
```

**State Descriptions:**

- **IDLE**: Waiting for gradient input (`update_valid='1'`)
- **MULTIPLY**: Compute `lr × gradient` (takes 1 cycle due to pipelining)
- **SCALE**: Scale result to parameter precision (remove extra fractional bits)
- **UPDATE**: Compute `param_new = param_old - scaled_gradient`
- **OUTPUT**: Output updated parameter

**Why 5 states?** Each arithmetic operation (multiply, shift, subtract) needs one clock cycle in pipelined design to avoid using values before they're computed.

#### Key Signals

**Inputs:**
- `gradient_data`: Gradient for one parameter (GRAD_WIDTH bits)
- `param_in_data`: Current parameter value (PARAM_WIDTH bits)
- `param_addr`: Which parameter to update
- `update_valid`: Start update trigger

**Outputs:**
- `param_out_data`: Updated parameter value (PARAM_WIDTH bits)
- `param_out_addr`: Parameter address (echoed back)
- `param_out_valid`: Update ready signal
- `ready`: Ready to accept new update

#### Fixed-Point Arithmetic

**Configuration:**
```vhdl
PARAM_WIDTH      => 16   -- Parameter bit width
GRAD_WIDTH       => 16   -- Gradient bit width
PARAM_FRAC_BITS  => 4    -- Fractional bits in parameters
GRAD_FRAC_BITS   => 4    -- Fractional bits in gradients
LR_FRAC_BITS     => 8    -- Learning rate fractional bits (higher precision)
LEARNING_RATE    => 25   -- Fixed-point value (25/256 ≈ 0.0977)
```

**Computation Details:**

1. **Learning Rate Representation:**
   ```
   lr = 25 (in Q0.8 format)
   lr_float = 25 / 2^8 = 25 / 256 = 0.09765625
   ```

2. **Multiply: lr × gradient**
   ```vhdl
   -- Inputs:
   --   lr_value: Q0.8 (9 bits total including sign)
   --   gradient: Q12.4 (16 bits: 12 integer, 4 fractional)
   -- Output:
   lr_times_grad = lr_value × gradient  -- Q13.12 (25 bits: 13 integer, 12 fractional)
   ```

3. **Scale: Convert Q13.12 → Q12.4**
   ```vhdl
   -- Remove extra fractional bits: 12 - 4 = 8 bits
   -- Also remove LR fractional bits: 8 bits
   -- Total shift: 8 + (4 - 4) = 8 bits
   grad_scaled = shift_right(lr_times_grad, LR_FRAC_BITS + (GRAD_FRAC_BITS - PARAM_FRAC_BITS))
               = shift_right(lr_times_grad, 8)  -- Q12.4
   ```

4. **Update with Saturation:**
   ```vhdl
   param_new = saturate(param_old - grad_scaled, PARAM_WIDTH)
   ```

   **Saturation prevents overflow:**
   ```vhdl
   if result > 2^15 - 1  then return 2^15 - 1   -- Max positive
   if result < -2^15     then return -2^15      -- Max negative
   else return result
   ```

#### Example Calculation

**Given:**
- `param_old = 5.0` (in Q12.4: `5.0 × 16 = 80`)
- `gradient = 2.0` (in Q12.4: `2.0 × 16 = 32`)
- `lr = 25/256 ≈ 0.0977`

**Step-by-step:**

1. **Multiply:** `lr_times_grad = 25 × 32 = 800` (Q13.12 format)
   - Floating point: `800 / 2^12 = 800 / 4096 = 0.1953`

2. **Scale:** `grad_scaled = 800 >> 8 = 3` (Q12.4 format)
   - Floating point: `3 / 16 = 0.1875`

3. **Update:** `param_new = 80 - 3 = 77` (Q12.4 format)
   - Floating point: `77 / 16 = 4.8125`

**Expected (PyTorch):** `5.0 - 0.0977 × 2.0 = 4.8046`
**Hardware Result:** `4.8125`
**Error:** `0.0078` ✅ Within tolerance!

#### Performance

- **Latency**: 5 clock cycles per parameter update
- **Throughput**: One update every 5 cycles (can be pipelined)
- **Resource Usage**:
  - 0 DSP slices (multiplier uses fabric)
  - ~300 LUTs (multiplier + control)
  - ~200 FFs (state machine + registers)

### Testing Results

**File:** `tests/test_sgd_optimizer.py`

| Test | Description | Result |
|------|-------------|--------|
| `test_sgd_single_update` | Single parameter update | ✅ PASS (0.0078 error) |
| `test_sgd_positive_negative_gradients` | Positive and negative gradients | ✅ PASS (0.05 error) |
| `test_sgd_multiple_updates` | 5 sequential updates | ✅ PASS (0.18 max error) |
| `test_sgd_zero_gradient` | Zero gradient (no change) | ✅ PASS (0.000 error) |
| `test_sgd_different_addresses` | Multiple addresses | ✅ PASS (0.05 error) |

**Accuracy:** Excellent match with PyTorch SGD (momentum=0)
- Typical error: < 0.1 (quantization noise)
- Maximum error: 0.18 (accumulates over multiple updates)

---

## Integration Strategy

### Training Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    Training Loop                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. FORWARD PASS                                            │
│     Input → Linear → ReLU → Linear → Output                │
│                                                             │
│  2. LOSS COMPUTATION                                        │
│     Output + Target → MSE Loss → Loss Value + Gradients    │
│                                                             │
│  3. BACKWARD PASS                                           │
│     Gradients → Linear_bwd → ReLU_bwd → Linear_bwd         │
│                      ↓            ↓            ↓            │
│                 grad_weight  grad_weight  grad_weight       │
│                                                             │
│  4. OPTIMIZER                                               │
│     For each parameter:                                     │
│       param_new = SGD_update(param_old, grad_weight)       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Control Flow

**Training Iteration Sequence:**

1. **Forward Pass** (existing components)
   - MLP computes predictions
   - Save activations for backward pass

2. **Loss Computation** (NEW - MSE Loss)
   - Input: predictions, targets
   - Output: loss value, grad_output (∂Loss/∂prediction)
   - Latency: NUM_OUTPUTS + 3 cycles

3. **Backward Pass** (existing components)
   - Linear Layer 2 backward: grad_output → grad_input, grad_weight2, grad_bias2
   - ReLU backward: grad_input → grad_input (masked)
   - Linear Layer 1 backward: grad_input → grad_weight1, grad_bias1

4. **Parameter Update** (NEW - SGD Optimizer)
   - For each gradient:
     - Send gradient + current weight to SGD
     - Receive updated weight
     - Write back to weight memory
   - Latency: 5 cycles per parameter

### Memory Requirements

**Weight Storage:**
- Layer 1: INPUT_SIZE × HIDDEN_SIZE weights (e.g., 4 × 8 = 32 weights)
- Layer 2: HIDDEN_SIZE × OUTPUT_SIZE weights (e.g., 8 × 2 = 16 weights)
- Total: 48 parameters × 16 bits = 96 bytes (< 1 BRAM)

**Gradient Storage (Temporary):**
- Same size as weights (can stream to optimizer, no storage needed!)

**Activation Storage (for backward):**
- Input: INPUT_SIZE × DATA_WIDTH
- Hidden: HIDDEN_SIZE × DATA_WIDTH
- Total: ~192 bits (registers, not BRAM)

---

## Resource Usage

### Per-Component Resource Budget

| Component | DSP Slices | LUTs | FFs | BRAM | Latency |
|-----------|-----------|------|-----|------|---------|
| **MSE Loss** | 0 | ~200 | ~100 | 0 | NUM_OUTPUTS + 3 cycles |
| **SGD Optimizer** | 0 | ~300 | ~200 | 0 | 5 cycles/param |
| **Linear Backward** | INPUT_SIZE | ~800 | ~600 | 0.5 | INPUT_SIZE + OUTPUT_SIZE cycles |
| **ReLU Backward** | 0 | ~50 | NUM_CHANNELS | 0 | 0 cycles (combinational) |

### Complete Training System Estimate

**For 2-layer MLP (4→8→2):**

| Resource Type | Forward Only | + Backward | + Optimizer & Loss | % of Artix-7 35T |
|---------------|--------------|------------|-------------------|------------------|
| **DSP Slices** | 2 | 10 | 10 | 11% |
| **LUTs** | 1200 | 2600 | 3100 | 15% |
| **FFs** | 800 | 1800 | 2100 | 5% |
| **BRAM** | 2.0 | 3.5 | 3.5 | 7% |

**Conclusion:** Complete training system fits comfortably in smallest Artix-7 with **>85% headroom**!

---

## Testing Results

### MSE Loss Function

**Test Suite:** `tests/test_mse_loss.py`
**Results:** ✅ 4/4 tests PASSED

```
test_mse_loss_basic                     PASS    Loss error: 0.000
test_mse_loss_zero_error                PASS    Loss error: 0.000
test_mse_loss_pytorch_validation        PASS    All 4 cases: 0.000 error
test_mse_loss_back_to_back              PASS    Sequential computations OK
```

**Key Findings:**
- Perfect accuracy for loss computation
- Perfect accuracy for gradient computation
- No accumulation errors in back-to-back mode

### SGD Optimizer

**Test Suite:** `tests/test_sgd_optimizer.py`
**Results:** ✅ 5/5 tests PASSED

```
test_sgd_single_update                  PASS    Error: 0.0078
test_sgd_positive_negative_gradients    PASS    Max error: 0.051
test_sgd_multiple_updates               PASS    Final error: 0.176 (5 iterations)
test_sgd_zero_gradient                  PASS    Error: 0.000
test_sgd_different_addresses            PASS    Max error: 0.055
```

**Key Findings:**
- Excellent accuracy for single updates (< 0.01 error)
- Small quantization errors accumulate over iterations (expected)
- Zero gradient correctly produces no change
- Address handling works correctly

### Comparison with PyTorch

**Test Configuration:**
- Fixed-point: Q12.4 (4 fractional bits)
- Learning rate: 25/256 ≈ 0.0977
- PyTorch: `torch.optim.SGD(lr=0.09765625, momentum=0.0)`

**Accuracy Summary:**

| Component | Typical Error | Max Error | Tolerance | Pass? |
|-----------|---------------|-----------|-----------|-------|
| MSE Loss | 0.000 | 0.000 | 0.5 | ✅ |
| MSE Gradient | 0.000 | 0.000 | 0.5 | ✅ |
| SGD Update (single) | 0.008 | 0.051 | 0.5 | ✅ |
| SGD Update (5 iter) | 0.176 | 0.176 | 0.5 | ✅ |

**Conclusion:** Fixed-point implementation matches PyTorch within acceptable tolerance!

---

## Design Decisions & Rationale

### 1. Why Vanilla SGD (No Momentum)?

**Decision:** Implement vanilla SGD first, add momentum later

**Rationale:**
- ✅ Simpler to implement and debug (fewer states, no velocity storage)
- ✅ Proves training capability without unnecessary complexity
- ✅ Sufficient for thesis demonstration (XOR, simple regression)
- ✅ Lower resource usage (no BRAM for velocity storage)
- 🔄 Momentum can be added later as enhancement (modular design)

**When to add momentum:**
- If training convergence is too slow for demos
- If tackling more complex problems (MNIST, etc.)
- As Phase 2.9 (optional enhancement) after complete pipeline works

### 2. Why Streaming Architecture?

**Decision:** Process one sample/parameter at a time

**Rationale:**
- ✅ Minimal memory footprint (no batch storage)
- ✅ Consistent with layer-wise deployment (thesis requirement)
- ✅ Easier to pipeline with existing forward/backward components
- ✅ Lower latency for single-sample inference
- ❌ Lower throughput than batch processing (acceptable trade-off)

### 3. Why Higher Precision for Loss and Learning Rate?

**Decision:** Use 8 fractional bits for loss and LR (vs 4 for data)

**Rationale:**
- ✅ Loss values can be very small (need precision)
- ✅ Learning rate needs fine-grained control (0.01, 0.001, etc.)
- ✅ Prevents underflow in gradient computation
- ✅ Minimal cost (just wider accumulators)

### 4. Why Separate States for Multiply/Scale/Update?

**Decision:** Use 5-state FSM instead of 1-cycle computation

**Rationale:**
- ✅ Avoids timing bugs (using value before it's computed)
- ✅ Proper pipelining (each operation gets one cycle)
- ✅ Easier to meet timing closure at high frequencies
- ✅ More readable and debuggable
- ❌ Higher latency (5 cycles vs 1 cycle)

---

## Next Steps

### Immediate (Phase 2.3)

1. **Extend `simple_mlp.vhd` with backward pass**
   - Add backward trigger port
   - Wire grad_output from loss to linear layer 2
   - Chain gradients: Linear2_bwd → ReLU_bwd → Linear1_bwd
   - Export all grad_weight signals for optimizer

2. **Create MLP backward test**
   - Test end-to-end gradient flow
   - Validate against PyTorch 2-layer MLP

### Short-term (Phase 2.8)

3. **Create training loop integration**
   - Top-level module: MLP + MSE Loss + SGD Optimizer
   - Control FSM: Forward → Loss → Backward → Update → Repeat
   - Test on XOR problem (classic NN validation)

4. **Validate training convergence**
   - Run 100+ epochs on XOR dataset
   - Verify loss decreases
   - Verify predictions improve
   - Measure convergence rate

### Future Enhancements (Phase 2.9+)

5. **Add momentum support to SGD**
   - Extend FSM with velocity storage
   - Validate against PyTorch SGD with momentum
   - Compare convergence speed

6. **Add Cross-Entropy Loss**
   - For classification tasks
   - Softmax + log-likelihood
   - More complex than MSE

7. **Batch Processing**
   - Accumulate gradients over multiple samples
   - More stable training
   - Higher throughput

---

## References

### Mathematical Background
- Goodfellow et al., "Deep Learning", Chapter 8 (Optimization)
- Ruder, "An overview of gradient descent optimization algorithms"

### PyTorch Validation
- PyTorch `torch.nn.MSELoss` documentation
- PyTorch `torch.optim.SGD` documentation
- PyTorch autograd system

### FPGA Training Literature
- Umuroglu et al., "FINN: A Framework for Fast, Scalable Binarized Neural Network Inference"
- Nurvitadhi et al., "Can FPGAs Beat GPUs in Accelerating Next-Generation Deep Neural Networks?"

---

**Document Version:** 1.0
**Last Updated:** 2025-11-06
**Status:** Complete - Components Implemented & Tested
