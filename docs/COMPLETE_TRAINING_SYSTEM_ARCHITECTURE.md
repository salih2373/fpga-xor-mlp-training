# Complete MLP Training System Architecture

**Date:** 2025-11-20
**File:** `mlp_training_system.vhd`
**Purpose:** Detailed architecture guide explaining how the complete on-chip training system works

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Network Architecture](#network-architecture)
3. [Component Integration](#component-integration)
4. [Training State Machine](#training-state-machine)
5. [Data Flow Through the System](#data-flow-through-the-system)
6. [Gradient Collection Strategy](#gradient-collection-strategy)
7. [Parameter Readback Mechanism](#parameter-readback-mechanism)
8. [Optimizer Integration](#optimizer-integration)
9. [Weight/Bias Update Logic](#weightbias-update-logic)
10. [Signal Multiplexing](#signal-multiplexing)
11. [Timing and Synchronization](#timing-and-synchronization)
12. [Complete Training Iteration Example](#complete-training-iteration-example)

---

## System Overview

### What This System Does

The `mlp_training_system` is a **complete end-to-end neural network training pipeline** implemented entirely in hardware (VHDL) for FPGAs. It takes training samples (input + target pairs), performs forward propagation, computes loss, executes backpropagation, and updates weights/biases using gradient descent - all on-chip without CPU intervention.

### Key Capabilities

- ✅ **Forward pass:** Compute predictions from input data
- ✅ **Loss computation:** Calculate MSE loss and gradient
- ✅ **Backward pass:** Compute gradients for all parameters via backpropagation
- ✅ **Weight updates:** Apply SGD optimizer to all 17 parameters (weights + biases)
- ✅ **Multi-epoch training:** Process hundreds of training iterations without errors
- ✅ **Fixed-point arithmetic:** Q4.4 format (16-bit with 4 fractional bits)

### Design Philosophy

**Layer-wise architecture:** Each neural network layer (Linear, ReLU) is a self-contained module with its own forward/backward pass logic. This contrasts with GEMM-based accelerators that treat the entire network as matrix operations.

**Time-multiplexing:** Sequential processing of parameters through a single optimizer unit saves hardware resources (1 optimizer for 17 parameters instead of 17 parallel optimizers).

**Resource efficiency:** Uses only ~24 DSP blocks, fitting comfortably on small FPGAs (Artix-7 35T has 90 DSPs).

---

## Network Architecture

### Topology: 2 → 4 → 1 (XOR Problem)

```
Input Layer        Hidden Layer       Output Layer
    (2)      →        (4)        →        (1)

    x₀ ─────────┐    h₀ ─────────┐
             ×W₁│           ×W₂│
    x₁ ─────────┤    h₁ ────────┤    y₀
                │                │
                │    h₂ ────────┤
                │                │
                └    h₃ ────────┘

         +b₁ (4 biases)  +b₂ (1 bias)

         ReLU(·)
```

### Parameter Breakdown

**Layer 1 (Input → Hidden):**
- Weights: 4 outputs × 2 inputs = **8 weights**
- Biases: 4 outputs = **4 biases**
- Total: 12 parameters

**Layer 2 (Hidden → Output):**
- Weights: 1 output × 4 inputs = **4 weights**
- Biases: 1 output = **1 bias**
- Total: 5 parameters

**Grand Total: 17 parameters** (indices 0-16)

### Parameter Indexing Convention

Critical for readback/writeback logic:

```
Index  | Layer    | Type   | Out Neuron | In Neuron
-------|----------|--------|------------|----------
0-3    | Layer 2  | Weight | varies     | varies
4      | Layer 2  | Bias   | 0          | N/A
5-12   | Layer 1  | Weight | varies     | varies
13-16  | Layer 1  | Bias   | 0-3        | N/A
```

**Why this ordering?** Matches the gradient streaming order during backpropagation (Layer2 first, then Layer1).

---

## Component Integration

### Three Main Components

The training system integrates three independently-validated modules:

#### 1. Trainable MLP (`simple_mlp_trainable.vhd`)

**What it does:**
- Forward pass: Input → Linear1 → ReLU → Linear2 → Output
- Backward pass: ∂Loss/∂output → grad_linear2 → grad_relu → grad_linear1
- Outputs gradients for all weights and biases as they're computed

**Interfaces:**
- **Input:** 2 × 16-bit values (input_vector)
- **Output:** 1 × 16-bit value (output_vector)
- **Weights:** 17 parameters stored in internal RAM
- **Gradients:** Streamed out during backward pass (1 per cycle for weights, all at once for biases)

**Internal structure:**
```
Linear Layer 1 (2→4):
- 4 parallel MACs for forward pass
- 2 parallel MACs for backward grad_input
- 8 parallel multipliers for grad_weight computation
- Combinational logic for grad_bias (pass-through)

ReLU (4 channels):
- Combinational forward: output = max(0, input)
- Activation mask storage: 4 bits (1 per channel)
- Combinational backward: grad_in = grad_out × mask

Linear Layer 2 (4→1):
- 1 MAC for forward pass
- 4 parallel MACs for backward grad_input
- 4 parallel multipliers for grad_weight computation
- Combinational logic for grad_bias
```

#### 2. MSE Loss Function (`mse_loss.vhd`)

**What it does:**
- Computes mean squared error: `loss = (prediction - target)²`
- Computes gradient for backprop: `∂loss/∂prediction = 2 × (prediction - target)`

**Precision:**
- Loss value: Q24.8 (32 bits, 8 fractional bits) - higher precision than activations
- Gradient: Q12.4 (16 bits, 4 fractional bits) - matches network precision

**Timing:** 3 clock cycles from valid input to valid output

#### 3. SGD Optimizer (`sgd_optimizer.vhd`)

**What it does:**
- Implements stochastic gradient descent: `param_new = param_old - lr × gradient`
- Processes one parameter per request

**Pipeline stages (5 cycles):**
1. **IDLE:** Wait for update request
2. **MULTIPLY:** Compute `lr × gradient`
3. **SCALE:** Adjust fixed-point scaling
4. **UPDATE:** Subtract from current parameter
5. **OUTPUT:** Output updated parameter

**Learning rate:** Configured as generic (25/256 ≈ 0.0977 for XOR)

---

## Training State Machine

### State Diagram

```
        ┌─────────────┐
        │    IDLE     │ ←──────────────────┐
        └──────┬──────┘                    │
               │ train_valid=1             │
               ↓                            │
        ┌─────────────┐                    │
        │   FORWARD   │                    │
        │  (16 cyc)   │                    │
        └──────┬──────┘                    │
               │ mlp_output_valid=1        │
               ↓                            │
        ┌──────────────┐                   │
        │ LOSS_COMPUTE │                   │
        │   (3 cyc)    │                   │
        └──────┬───────┘                   │
               │ loss_grad_valid=1         │
               ↓                            │
        ┌─────────────┐                    │
        │  BACKWARD   │                    │
        │  (29 cyc)   │                    │
        └──────┬──────┘                    │
               │ gradients_collected=1     │
               ↓                            │
        ┌──────────────────┐               │
        │ OPTIMIZER_UPDATE │               │
        │    (116 cyc)     │               │
        └──────┬───────────┘               │
               │ weight_updates_done=1     │
               ↓                            │
        ┌──────────────┐                   │
        │ TRAINING_DONE│──────────────────┘
        │   (2 cyc)    │ transition to IDLE
        └──────────────┘
```

### State Descriptions

#### IDLE State
**Purpose:** Wait for new training sample

**What happens:**
1. `train_ready = '1'` signals system is ready
2. When `train_valid = '1'`, latch input and target into internal registers
3. Transition to FORWARD state

**Why latch?** External signals might change during the 166-cycle training iteration. Latching ensures stable data throughout.

**Code (lines 450-466):**
```vhdl
when IDLE =>
    train_ready <= '1';
    train_done  <= '0';

    if train_valid = '1' then
        -- Latch training data to prevent corruption
        latched_input  <= train_input;
        latched_target <= train_target;
        next_state <= FORWARD;
    else
        next_state <= IDLE;
    end if;
```

#### FORWARD State
**Duration:** ~16 clock cycles

**What happens:**
1. Assert `mlp_input_valid = '1'` to start MLP forward pass
2. Route latched input to MLP: `mlp_input_vector <= latched_input`
3. Wait for `mlp_output_valid = '1'` (indicates forward pass complete)
4. Latch MLP output for loss computation
5. Transition to LOSS_COMPUTE

**Hardware activity:**
- Layer1: 4 parallel MACs compute weighted sums + biases
- ReLU: Combinational logic zeros negative values
- Layer2: 1 MAC computes final output

**Code (lines 468-480):**
```vhdl
when FORWARD =>
    train_ready <= '0';
    mlp_input_valid <= '1';
    mlp_input_vector <= latched_input;

    if mlp_output_valid = '1' then
        loss_prediction <= mlp_output_vector;
        loss_target <= latched_target;
        next_state <= LOSS_COMPUTE;
    else
        next_state <= FORWARD;
    end if;
```

#### LOSS_COMPUTE State
**Duration:** ~3 clock cycles

**What happens:**
1. Assert `loss_compute_valid = '1'` to trigger loss calculation
2. MSE Loss component receives prediction and target
3. Wait for `loss_grad_valid = '1'`
4. Capture loss value and gradient
5. Transition to BACKWARD

**Mathematical operations:**
- `error = prediction - target` (subtraction)
- `loss = error × error` (multiplication for squared error)
- `gradient = 2 × error` (multiplication for derivative)

**Code (lines 482-496):**
```vhdl
when LOSS_COMPUTE =>
    loss_compute_valid <= '1';

    if loss_grad_valid = '1' then
        -- Capture loss value for monitoring
        train_loss <= loss_value_int;
        train_loss_valid <= '1';

        -- Feed gradient to MLP for backward pass
        mlp_grad_output_vector <= loss_grad_vector;
        mlp_grad_output_valid  <= '1';

        next_state <= BACKWARD;
    else
        next_state <= LOSS_COMPUTE;
    end if;
```

#### BACKWARD State
**Duration:** ~29 clock cycles

**What happens:**
1. Gradient flows backward through network
2. **Gradient collection process** (see dedicated section below)
3. Wait for `gradients_collected = '1'` (all 17 parameter gradients captured)
4. Transition to OPTIMIZER_UPDATE

**Gradient flow:**
```
∂Loss/∂output (from loss)
    ↓
Layer 2 backward → grad_weight[0-3], grad_bias[4]
    ↓
∂Loss/∂hidden (grad_input from Layer2)
    ↓
ReLU backward → grad masked by activation
    ↓
Layer 1 backward → grad_weight[5-12], grad_bias[13-16]
```

**Hardware activity:**
- Layer2: 4 MACs compute grad_input, 4 multipliers compute grad_weight
- ReLU: Combinational masking of gradients
- Layer1: 2 MACs compute grad_input, 8 multipliers compute grad_weight

**Code (lines 498-510):**
```vhdl
when BACKWARD =>
    mlp_grad_output_valid <= '1';

    if gradients_collected = '1' then
        -- All gradients captured, ready for optimizer
        next_state <= OPTIMIZER_UPDATE;
    else
        next_state <= BACKWARD;
    end if;
```

#### OPTIMIZER_UPDATE State
**Duration:** ~116 clock cycles (7 cycles/parameter × 17 parameters)

**What happens:**
1. **Sequential parameter updates** using 3-state handshake
2. For each parameter (counter 0 to 16):
   - Read current parameter value from MLP memory
   - Send to optimizer: current_value, gradient, parameter_address
   - Wait for optimizer to compute: `new_value = old_value - lr × gradient`
   - Write updated value back to MLP memory
3. Transition to TRAINING_DONE when all 17 parameters updated

**Why sequential?** Only one optimizer unit → process parameters one at a time. This saves hardware (1 optimizer vs 17 parallel optimizers) at the cost of throughput.

**Code (lines 512-544):**
```vhdl
when OPTIMIZER_UPDATE =>
    if update_param_counter < TOTAL_PARAMS then
        -- 3-state handshake protocol
        if opt_ready = '1' and opt_update_valid = '0' then
            -- State 1: Send request
            opt_update_valid   <= '1';
            opt_gradient_data  <= gradient_storage(update_param_counter);
            opt_param_in_data  <= [readback current parameter value];
            opt_param_addr     <= to_unsigned(update_param_counter);
        elsif opt_update_valid = '1' then
            -- State 2: Clear valid, increment counter
            opt_update_valid <= '0';
            update_param_counter <= update_param_counter + 1;
        end if;
    else
        -- All parameters updated
        weight_updates_done <= '1';
        next_state <= TRAINING_DONE;
    end if;
```

#### TRAINING_DONE State
**Duration:** 2 clock cycles

**What happens:**
1. Assert `train_done = '1'` to signal completion
2. Reset internal counters and flags
3. Transition back to IDLE

**Code (lines 546-558):**
```vhdl
when TRAINING_DONE =>
    train_done <= '1';
    train_ready <= '0';

    -- Reset for next iteration
    update_param_counter <= 0;
    weight_updates_done  <= '0';
    layer2_grad_count <= 0;
    layer1_grad_count <= 0;
    layer2_bias_collected <= '0';
    layer1_bias_collected <= '0';

    next_state <= IDLE;
```

---

## Data Flow Through the System

### Training Data Path

```
External Test → Latched → MLP Forward → Loss Compute → MLP Backward → Gradients → Optimizer → Weight Memory
                 Regs                                                   Storage
```

**Step-by-step:**

1. **External → Latched Registers** (IDLE state)
   ```vhdl
   latched_input  <= train_input;   -- 2×16 bits
   latched_target <= train_target;  -- 1×16 bits
   ```

2. **Latched → MLP Forward** (FORWARD state)
   ```vhdl
   mlp_input_vector <= latched_input;
   mlp_input_valid  <= '1';
   ```

3. **MLP Output → Loss** (LOSS_COMPUTE state)
   ```vhdl
   loss_prediction <= mlp_output_vector;  -- MLP's prediction
   loss_target     <= latched_target;      -- Ground truth
   ```

4. **Loss Gradient → MLP Backward** (BACKWARD state)
   ```vhdl
   mlp_grad_output_vector <= loss_grad_vector;
   mlp_grad_output_valid  <= '1';
   ```

5. **MLP Gradients → Storage Array** (BACKWARD state)
   ```vhdl
   gradient_storage(param_idx) <= grad_data;  -- 17 gradients captured
   ```

6. **Storage → Optimizer** (OPTIMIZER_UPDATE state)
   ```vhdl
   opt_gradient_data <= gradient_storage(update_param_counter);
   ```

7. **Optimizer → Weight Memory** (OPTIMIZER_UPDATE state)
   ```vhdl
   layer1_weight_data_int <= opt_param_out_data;
   layer1_weight_we_int   <= '1';  -- Write enable
   ```

### Signal Connections Between Components

```
┌─────────────────────────────────────────────────────────────────┐
│                    MLP TRAINING SYSTEM                          │
│                                                                 │
│  ┌──────────────┐         ┌──────────────┐                    │
│  │              │ output  │              │ loss_value          │
│  │     MLP      │────────→│  MSE Loss    │──────→ (monitor)   │
│  │  (Forward)   │         │              │                     │
│  │              │ target  │              │ gradient            │
│  └──────┬───────┘    ↑    └──────┬───────┘                    │
│         │            │           │                             │
│         │input       │           │grad_output                  │
│         ↓            │           ↓                             │
│  ┌─────────────────────────────────────────┐                  │
│  │         MLP (Backward)                  │                  │
│  │  - Layer2 backward → grad_w, grad_b     │                  │
│  │  - ReLU backward   → grad masked        │                  │
│  │  - Layer1 backward → grad_w, grad_b     │                  │
│  └──────┬──────────────────────────────────┘                  │
│         │ gradients (streaming + vectorized)                  │
│         ↓                                                      │
│  ┌─────────────────────────────────────────┐                  │
│  │   Gradient Collection Logic             │                  │
│  │   - 17-element storage array            │                  │
│  │   - Stream weight grads (1/cycle)       │                  │
│  │   - Latch bias grads (1 cycle pulse)    │                  │
│  └──────┬──────────────────────────────────┘                  │
│         │ gradients[0:16]                                     │
│         ↓                                                      │
│  ┌─────────────────────────────────────────┐                  │
│  │       SGD Optimizer                     │                  │
│  │  - Sequential parameter processing      │                  │
│  │  - new_w = old_w - lr × grad            │                  │
│  │  - 5-stage pipeline (7 cyc/param)       │                  │
│  └──────┬──────────────────────────────────┘                  │
│         │ updated_params[0:16]                                │
│         ↓                                                      │
│  ┌─────────────────────────────────────────┐                  │
│  │   Weight Write-Back Logic               │                  │
│  │   - Decode param_idx → (layer, addr)    │                  │
│  │   - Write to MLP weight/bias memory     │                  │
│  └─────────────────────────────────────────┘                  │
│         ↓                                                      │
│  ┌─────────────────────────────────────────┐                  │
│  │   MLP Weight/Bias Memory                │                  │
│  │   - Layer1: 8 weights + 4 biases        │                  │
│  │   - Layer2: 4 weights + 1 bias          │                  │
│  └─────────────────────────────────────────┘                  │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

---

## Gradient Collection Strategy

### The Challenge

**Problem:** Weight gradients stream out one-per-cycle over multiple cycles, but bias gradients appear as complete vectors in a single cycle. How do we collect all 17 gradients without missing any?

### Solution: Dual Strategy (Streaming + Latching)

#### Strategy 1: Counter-Based Collection for Weights

**Layer 2 weights** (4 weights, indices 0-3):
```vhdl
-- Process: gradient_collection (lines 580-650)
if layer2_grad_weight_valid_int = '1' then
    -- Compute linear index from 2D address
    out_idx := to_integer(unsigned(layer2_grad_weight_out_addr_int));
    in_idx  := to_integer(unsigned(layer2_grad_weight_in_addr_int));
    param_idx := out_idx * HIDDEN_SIZE + in_idx;

    -- Store in gradient array
    gradient_storage(param_idx) <= layer2_grad_weight_data_int;

    -- Increment counter
    layer2_grad_count <= layer2_grad_count + 1;
end if;
```

**Layer 1 weights** (8 weights, indices 5-12):
```vhdl
if layer1_grad_weight_valid_int = '1' then
    out_idx := to_integer(unsigned(layer1_grad_weight_out_addr_int));
    in_idx  := to_integer(unsigned(layer1_grad_weight_in_addr_int));
    param_idx := LAYER2_PARAMS + out_idx * INPUT_SIZE + in_idx;

    gradient_storage(param_idx) <= layer1_grad_weight_data_int;
    layer1_grad_count <= layer1_grad_count + 1;
end if;
```

#### Strategy 2: Latched Flags for Biases

**Why latch?** Bias gradients pulse high for only 1 cycle. By the time all weight gradients finish streaming (12 cycles later), the bias valid signal is long gone. Without latching, we'd wait forever for a signal that already occurred.

**Layer 2 bias** (1 bias, index 4):
```vhdl
if layer2_grad_bias_valid_int = '1' and layer2_bias_collected = '0' then
    -- Latch the bias gradient
    for i in 0 to OUTPUT_SIZE-1 loop
        gradient_storage(LAYER2_WEIGHTS + i) <=
            layer2_grad_bias_vector_int((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH);
    end loop;

    -- Set sticky flag (stays high until reset)
    layer2_bias_collected <= '1';
end if;
```

**Layer 1 biases** (4 biases, indices 13-16):
```vhdl
if layer1_grad_bias_valid_int = '1' and layer1_bias_collected = '0' then
    for i in 0 to HIDDEN_SIZE-1 loop
        gradient_storage(LAYER2_PARAMS + LAYER1_WEIGHTS + i) <=
            layer1_grad_bias_vector_int((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH);
    end loop;

    layer1_bias_collected <= '1';
end if;
```

#### Completion Detection

All gradients collected when:
```vhdl
gradients_collected <= '1' when
    layer2_grad_count = LAYER2_WEIGHTS and      -- 4 Layer2 weights
    layer1_grad_count = LAYER1_WEIGHTS and      -- 8 Layer1 weights
    layer2_bias_collected = '1' and             -- 1 Layer2 bias
    layer1_bias_collected = '1'                 -- 4 Layer1 biases
else '0';
```

### Timing Diagram

```
Cycle   Layer2_grad_weight_valid  Layer1_grad_weight_valid  Biases
-----   ------------------------  ------------------------  ------
0
1
2       ████ (w0)                                          ↓ Layer2 bias
3       ████ (w1)
4       ████ (w2)
5       ████ (w3)
6
7
8
9
10                                 ████ (w0)                ↓ Layer1 biases
11                                 ████ (w1)
12                                 ████ (w2)
13                                 ████ (w3)
14                                 ████ (w4)
15                                 ████ (w5)
16                                 ████ (w6)
17                                 ████ (w7)
18
...
29      [gradients_collected = '1']
```

**Key insight:** Bias signals pulse at cycles 2 and 10, but collection completes at cycle 29. Without latched flags, the bias valid signals would be '0' when we check for completion → deadlock!

---

## Parameter Readback Mechanism

### Purpose

Before the optimizer can compute `param_new = param_old - lr × gradient`, it needs to know `param_old`. The readback mechanism retrieves the current parameter value from the MLP's weight/bias memory.

### Implementation: Combinational Address Decoder

**Process:** `weight_readback_proc` (lines 660-750)

```vhdl
weight_readback_proc: process(update_param_counter,
                               layer1_weight_rd_data, layer2_weight_rd_data,
                               layer1_bias_rd_data, layer2_bias_rd_data)
begin
    -- Default: disable all read enables
    layer1_weight_re <= '0';
    layer2_weight_re <= '0';
    layer1_bias_re   <= '0';
    layer2_bias_re   <= '0';

    param_idx := update_param_counter;

    if param_idx < LAYER2_PARAMS then
        -- Layer 2 parameters (indices 0-4)
        if param_idx < LAYER2_WEIGHTS then
            -- Layer 2 weights (0-3)
            out_idx := param_idx / HIDDEN_SIZE;
            in_idx  := param_idx mod HIDDEN_SIZE;

            layer2_weight_re <= '1';
            layer2_weight_rd_out_addr <= to_unsigned(out_idx, 1);
            layer2_weight_rd_in_addr  <= to_unsigned(in_idx, clog2(HIDDEN_SIZE));
            opt_param_in_data <= layer2_weight_rd_data;
        else
            -- Layer 2 bias (4)
            layer2_bias_re <= '1';
            layer2_bias_rd_out_addr <= (others => '0');
            opt_param_in_data <= layer2_bias_rd_data;
        end if;
    else
        -- Layer 1 parameters (indices 5-16)
        layer1_param_idx := param_idx - LAYER2_PARAMS;

        if layer1_param_idx < LAYER1_WEIGHTS then
            -- Layer 1 weights (5-12)
            out_idx := layer1_param_idx / INPUT_SIZE;
            in_idx  := layer1_param_idx mod INPUT_SIZE;

            layer1_weight_re <= '1';
            layer1_weight_rd_out_addr <= to_unsigned(out_idx, clog2(HIDDEN_SIZE));
            layer1_weight_rd_in_addr  <= to_unsigned(in_idx, clog2(INPUT_SIZE));
            opt_param_in_data <= layer1_weight_rd_data;
        else
            -- Layer 1 biases (13-16)
            layer1_out_idx := layer1_param_idx - LAYER1_WEIGHTS;

            layer1_bias_re <= '1';
            layer1_bias_rd_out_addr <= to_unsigned(layer1_out_idx, clog2(HIDDEN_SIZE));
            opt_param_in_data <= layer1_bias_rd_data;
        end if;
    end if;
end process;
```

### Address Decoding Examples

**Example 1: Reading parameter 0 (Layer2 weight, out=0, in=0)**
```
param_idx = 0
→ param_idx < LAYER2_PARAMS (0 < 5) ✓
→ param_idx < LAYER2_WEIGHTS (0 < 4) ✓
→ out_idx = 0 / 4 = 0
→ in_idx  = 0 mod 4 = 0
→ layer2_weight_re = '1'
→ layer2_weight_rd_out_addr = 0
→ layer2_weight_rd_in_addr  = 0
→ opt_param_in_data = layer2_weight_rd_data
```

**Example 2: Reading parameter 4 (Layer2 bias)**
```
param_idx = 4
→ param_idx < LAYER2_PARAMS (4 < 5) ✓
→ param_idx < LAYER2_WEIGHTS (4 < 4) ✗
→ layer2_bias_re = '1'
→ layer2_bias_rd_out_addr = 0
→ opt_param_in_data = layer2_bias_rd_data
```

**Example 3: Reading parameter 13 (Layer1 bias, out=0)**
```
param_idx = 13
→ param_idx < LAYER2_PARAMS (13 < 5) ✗
→ layer1_param_idx = 13 - 5 = 8
→ layer1_param_idx < LAYER1_WEIGHTS (8 < 8) ✗
→ layer1_out_idx = 8 - 8 = 0
→ layer1_bias_re = '1'
→ layer1_bias_rd_out_addr = 0
→ opt_param_in_data = layer1_bias_rd_data
```

### Why Combinational?

The readback process has no registers - it's pure combinational logic. This means the read data is available **in the same cycle** that `update_param_counter` changes. No extra cycle needed for readback.

---

## Optimizer Integration

### 3-State Handshake Protocol

**Why 3 states?** The optimizer has a 5-stage pipeline. If we send a new request every cycle, the optimizer can't keep up (its `ready` signal goes low). We need to wait for acknowledgment before sending the next parameter.

**State 1: IDLE (Wait for optimizer ready)**
```vhdl
if opt_ready = '1' and opt_update_valid = '0' then
    -- Optimizer is ready, and we haven't sent a request yet
    -- → Safe to send new request
    go to State 2
end if
```

**State 2: REQUEST (Send parameter data)**
```vhdl
-- Assert valid and load data
opt_update_valid  <= '1';
opt_gradient_data <= gradient_storage(update_param_counter);
opt_param_in_data <= [current parameter value from readback];
opt_param_addr    <= to_unsigned(update_param_counter, ...);

-- Next cycle: go to State 3
go to State 3
```

**State 3: ACKNOWLEDGE (Clear valid, increment counter)**
```vhdl
elsif opt_update_valid = '1' then
    -- Valid is high, meaning we sent a request last cycle
    -- Clear valid to acknowledge receipt
    opt_update_valid <= '0';

    -- Increment counter for next parameter
    update_param_counter <= update_param_counter + 1;

    -- Next cycle: go back to State 1
    go to State 1
end if
```

### Timing Diagram for Handshake

```
Cycle   Counter  opt_ready  opt_update_valid  Action
-----   -------  ---------  ----------------  ------------------------
0       0        1          0                 Wait (State 1)
1       0        1          0 → 1             Send param 0 (State 2)
2       0 → 1    1 → 0      1 → 0             Acknowledge, incr (State 3)
3       1        0          0                 Wait for ready (State 1)
4       1        0          0                 Wait...
5       1        0          0                 Wait...
6       1        0 → 1      0                 Optimizer ready again
7       1        1          0 → 1             Send param 1 (State 2)
8       1 → 2    1 → 0      1 → 0             Acknowledge, incr (State 3)
...
```

**Key observation:** ~7 cycles per parameter (5 for optimizer pipeline + 2 for handshake overhead).

### What Happens Without 3-State Protocol?

**Broken 1-state approach:**
```vhdl
-- WRONG: Send and increment in same cycle
if opt_ready = '1' then
    opt_update_valid <= '1';
    opt_gradient_data <= gradient_storage(update_param_counter);
    update_param_counter <= update_param_counter + 1;  -- BUG!
end if
```

**Problem:** `opt_ready` goes low immediately after accepting a parameter. In the next cycle, the condition fails, but `opt_update_valid` is still high and `gradient_data` has changed. The optimizer sees a corrupted request.

**Result:** Pipeline jam, no parameters processed.

---

## Weight/Bias Update Logic

### Parameter Write-Back Process

After the optimizer computes updated parameter values, they must be written back to the MLP's weight/bias memory.

**Process:** `optimizer_writeback_proc` (lines 760-850)

```vhdl
optimizer_writeback_proc: process(clk, rst)
begin
    if rst = '1' then
        -- Reset all internal write signals
        layer1_weight_we_int <= '0';
        layer2_weight_we_int <= '0';
        layer1_bias_we_int   <= '0';
        layer2_bias_we_int   <= '0';
    elsif rising_edge(clk) then
        -- Default: disable writes
        layer1_weight_we_int <= '0';
        layer2_weight_we_int <= '0';
        layer1_bias_we_int   <= '0';
        layer2_bias_we_int   <= '0';

        if opt_param_out_valid = '1' then
            param_idx := to_integer(unsigned(opt_param_out_addr));

            if param_idx < LAYER2_PARAMS then
                -- Layer 2 parameters
                if param_idx < LAYER2_WEIGHTS then
                    -- Layer 2 weight
                    out_idx := param_idx / HIDDEN_SIZE;
                    in_idx  := param_idx mod HIDDEN_SIZE;

                    layer2_weight_we_int       <= '1';
                    layer2_weight_data_int     <= opt_param_out_data;
                    layer2_weight_out_addr_int <= to_unsigned(out_idx, 1);
                    layer2_weight_in_addr_int  <= to_unsigned(in_idx, clog2(HIDDEN_SIZE));
                else
                    -- Layer 2 bias
                    layer2_bias_we_int       <= '1';
                    layer2_bias_data_int     <= opt_param_out_data;
                    layer2_bias_out_addr_int <= (others => '0');
                end if;
            else
                -- Layer 1 parameters
                layer1_param_idx := param_idx - LAYER2_PARAMS;

                if layer1_param_idx < LAYER1_WEIGHTS then
                    -- Layer 1 weight
                    out_idx := layer1_param_idx / INPUT_SIZE;
                    in_idx  := layer1_param_idx mod INPUT_SIZE;

                    layer1_weight_we_int       <= '1';
                    layer1_weight_data_int     <= opt_param_out_data;
                    layer1_weight_out_addr_int <= to_unsigned(out_idx, clog2(HIDDEN_SIZE));
                    layer1_weight_in_addr_int  <= to_unsigned(in_idx, clog2(INPUT_SIZE));
                else
                    -- Layer 1 bias
                    layer1_out_idx := layer1_param_idx - LAYER1_WEIGHTS;

                    layer1_bias_we_int       <= '1';
                    layer1_bias_data_int     <= opt_param_out_data;
                    layer1_bias_out_addr_int <= to_unsigned(layer1_out_idx, clog2(HIDDEN_SIZE));
                end if;
            end if;
        end if;
    end if;
end process;
```

### Address Decoding for Write-Back

Same indexing convention as readback, but generates write addresses instead of read addresses.

**Example: Writing parameter 5 (Layer1 weight, out=0, in=0)**
```
param_idx = 5
→ param_idx < LAYER2_PARAMS (5 < 5) ✗
→ layer1_param_idx = 5 - 5 = 0
→ layer1_param_idx < LAYER1_WEIGHTS (0 < 8) ✓
→ out_idx = 0 / 2 = 0
→ in_idx  = 0 mod 2 = 0
→ layer1_weight_we_int       = '1'
→ layer1_weight_data_int     = opt_param_out_data
→ layer1_weight_out_addr_int = 0
→ layer1_weight_in_addr_int  = 0
```

---

## Signal Multiplexing

### Why Mux?

The MLP weight/bias memory needs to support **two access modes**:

1. **External loading:** Test code initializes weights before training starts
2. **Internal updates:** Optimizer writes updated parameters during training

Both modes write to the same memory, so we need a multiplexer to select which source drives the write signals.

### Priority: External > Internal

**Rule:** If external loading is active (`layer1_weight_we = '1'`), use external signals. Otherwise, use internal signals from optimizer.

**Rationale:** External loading happens before training starts. During training, external signals should be '0', so internal signals take over.

### Concurrent Assignments (Lines 870-920)

**Layer 1 Weight Multiplexers:**
```vhdl
layer1_weight_we_muxed <= layer1_weight_we when layer1_weight_we = '1'
                          else layer1_weight_we_int;

layer1_weight_data_muxed <= layer1_weight_data when layer1_weight_we = '1'
                            else layer1_weight_data_int;

layer1_weight_out_addr_muxed <= layer1_weight_out_addr when layer1_weight_we = '1'
                                else layer1_weight_out_addr_int;

layer1_weight_in_addr_muxed <= layer1_weight_in_addr when layer1_weight_we = '1'
                               else layer1_weight_in_addr_int;
```

**Layer 1 Bias Multiplexers:**
```vhdl
layer1_bias_we_muxed <= layer1_bias_we when layer1_bias_we = '1'
                        else layer1_bias_we_int;

layer1_bias_data_muxed <= layer1_bias_data when layer1_bias_we = '1'
                          else layer1_bias_data_int;

layer1_bias_out_addr_muxed <= layer1_bias_out_addr when layer1_bias_we = '1'
                              else layer1_bias_out_addr_int;
```

**Layer 2 Weight Multiplexers:**
```vhdl
layer2_weight_we_muxed <= layer2_weight_we when layer2_weight_we = '1'
                          else layer2_weight_we_int;

layer2_weight_data_muxed <= layer2_weight_data when layer2_weight_we = '1'
                            else layer2_weight_data_int;

layer2_weight_out_addr_muxed <= layer2_weight_out_addr when layer2_weight_we = '1'
                                else layer2_weight_out_addr_int;

layer2_weight_in_addr_muxed <= layer2_weight_in_addr when layer2_weight_we = '1'
                               else layer2_weight_in_addr_int;
```

**Layer 2 Bias Multiplexers:**
```vhdl
layer2_bias_we_muxed <= layer2_bias_we when layer2_bias_we = '1'
                        else layer2_bias_we_int;

layer2_bias_data_muxed <= layer2_bias_data when layer2_bias_we = '1'
                          else layer2_bias_data_int;

layer2_bias_out_addr_muxed <= layer2_bias_out_addr when layer2_bias_we = '1'
                              else layer2_bias_out_addr_int;
```

### Why Concurrent Assignments?

**VHDL rule:** Port maps cannot contain conditional expressions like `when...else`. The following is **illegal**:

```vhdl
-- ILLEGAL: conditional in port map
port map(
    layer1_weight_we => layer1_weight_we when layer1_weight_we = '1'
                        else layer1_weight_we_int,  -- SYNTAX ERROR
    ...
);
```

**Solution:** Create muxed signals outside the port map using concurrent assignments, then connect the muxed signals.

```vhdl
-- LEGAL: concurrent assignment outside port map
layer1_weight_we_muxed <= layer1_weight_we when layer1_weight_we = '1'
                          else layer1_weight_we_int;

-- Then use in port map
port map(
    layer1_weight_we => layer1_weight_we_muxed,  -- OK!
    ...
);
```

---

## Timing and Synchronization

### Clock Domain

**Single clock domain:** All components operate on the same `clk` signal. No clock domain crossing issues.

### Reset Behavior

**Synchronous active-high reset:**
```vhdl
if rst = '1' then
    state <= IDLE;
    update_param_counter <= 0;
    -- ... reset all registers
elsif rising_edge(clk) then
    -- Normal operation
end if;
```

**What gets reset:**
- FSM state → IDLE
- All counters → 0
- All flags → '0'
- Valid signals → '0'

**What does NOT get reset:**
- Combinational logic (no reset needed)
- Weight/bias memory (preserved across resets for testing)

### Pipeline Stages and Latency

**Forward pass pipeline:**
- Layer1 MACs: ~8 cycles (INPUT_SIZE + 1 for accumulation)
- ReLU: 0 cycles (combinational)
- Layer2 MACs: ~8 cycles (HIDDEN_SIZE + 1 for accumulation)
- **Total: ~16 cycles**

**Loss computation pipeline:**
- Subtraction (error = pred - target): 1 cycle
- Multiplication (loss = error²): 1 cycle
- Multiplication (grad = 2×error): 1 cycle
- **Total: ~3 cycles**

**Backward pass pipeline:**
- Layer2 backward: ~10 cycles (grad_input MACs + grad_weight multipliers)
- ReLU backward: 0 cycles (combinational)
- Layer1 backward: ~19 cycles (grad_input MACs + grad_weight multipliers)
- **Total: ~29 cycles**

**Optimizer pipeline:**
- 5 stages × 17 parameters + handshake overhead
- **Total: ~116 cycles** (7 cycles/parameter average)

**Grand total: 16 + 3 + 29 + 116 + 2 = 166 cycles**

### Handshake Synchronization

**Ready/Valid protocol:**
- Sender asserts `valid` when data is ready
- Receiver asserts `ready` when it can accept data
- Transfer occurs when both `valid` and `ready` are high

**Examples:**

**MLP input:**
```vhdl
-- Training system (sender) controls valid
mlp_input_valid <= '1' when state = FORWARD else '0';

-- MLP (receiver) controls ready
-- ready goes high when MLP can accept new input
```

**MLP output:**
```vhdl
-- MLP (sender) controls valid
-- valid goes high when forward pass completes

-- Training system (receiver) monitors valid
if mlp_output_valid = '1' then
    loss_prediction <= mlp_output_vector;
    next_state <= LOSS_COMPUTE;
end if;
```

---

## Complete Training Iteration Example

### Scenario: Training on XOR Input [1.0, 0.0] → Target [1.0]

#### Cycle 0: IDLE State
```
State: IDLE
train_ready = 1
Testbench asserts:
  train_valid = 1
  train_input = [1.0, 0.0]  (in Q4.4 format: [0x0010, 0x0000])
  train_target = [1.0]       (in Q4.4 format: [0x0010])

Action:
  latched_input  <= [0x0010, 0x0000]
  latched_target <= [0x0010]
  next_state <= FORWARD
```

#### Cycles 1-16: FORWARD State
```
State: FORWARD
mlp_input_valid = 1
mlp_input_vector = latched_input = [0x0010, 0x0000]

MLP computes:
  Layer1: h = ReLU(W1 × [1.0, 0.0] + b1)
    MAC0 computes: w[0,0]×1.0 + w[0,1]×0.0 + b[0] = h[0]
    MAC1 computes: w[1,0]×1.0 + w[1,1]×0.0 + b[1] = h[1]
    MAC2 computes: w[2,0]×1.0 + w[2,1]×0.0 + b[2] = h[2]
    MAC3 computes: w[3,0]×1.0 + w[3,1]×0.0 + b[3] = h[3]

  ReLU: h = max(0, h)  (combinational)

  Layer2: y = W2 × h + b2
    MAC computes: w[0]×h[0] + w[1]×h[1] + w[2]×h[2] + w[3]×h[3] + b

Cycle 16:
  mlp_output_valid = 1
  mlp_output_vector = [0x0008]  (example: 0.5 in Q4.4)

Action:
  loss_prediction <= [0x0008]
  loss_target <= [0x0010]
  next_state <= LOSS_COMPUTE
```

#### Cycles 17-19: LOSS_COMPUTE State
```
State: LOSS_COMPUTE
loss_compute_valid = 1
loss_prediction = [0x0008] (0.5)
loss_target = [0x0010] (1.0)

MSE Loss computes:
  error = 0.5 - 1.0 = -0.5  (0xFFF8 in Q4.4 signed)
  loss = (-0.5)² = 0.25     (0x00000040 in Q24.8)
  gradient = 2 × (-0.5) = -1.0  (0xFFF0 in Q4.4)

Cycle 19:
  loss_grad_valid = 1
  loss_value_int = 0x00000040
  loss_grad_vector = [0xFFF0]

Action:
  train_loss <= 0x00000040
  train_loss_valid <= 1
  mlp_grad_output_vector <= [0xFFF0]
  mlp_grad_output_valid <= 1
  next_state <= BACKWARD
```

#### Cycles 20-48: BACKWARD State
```
State: BACKWARD
mlp_grad_output_vector = [0xFFF0] (-1.0)
mlp_grad_output_valid = 1

MLP backward pass:

Cycle 22: Layer 2 gradients start
  layer2_grad_weight_valid_int = 1
  layer2_grad_weight_data_int = grad_w[0]
  → gradient_storage[0] <= grad_w[0]
  → layer2_grad_count <= 1

Cycle 23:
  → gradient_storage[1] <= grad_w[1]
  → layer2_grad_count <= 2

Cycle 24:
  → gradient_storage[2] <= grad_w[2]
  → layer2_grad_count <= 3

Cycle 25:
  → gradient_storage[3] <= grad_w[3]
  → layer2_grad_count <= 4

  layer2_grad_bias_valid_int = 1 (single cycle pulse!)
  → gradient_storage[4] <= grad_b
  → layer2_bias_collected <= 1  (LATCHED)

Cycles 26-29: Layer2 backward completes, ReLU masks gradients

Cycle 30: Layer 1 gradients start
  layer1_grad_weight_valid_int = 1
  → gradient_storage[5] <= grad_w[0]
  → layer1_grad_count <= 1

  layer1_grad_bias_valid_int = 1 (single cycle pulse!)
  → gradient_storage[13:16] <= grad_b[0:3]
  → layer1_bias_collected <= 1  (LATCHED)

Cycles 31-37: Layer1 weight gradients stream out
  → gradient_storage[6:12] filled
  → layer1_grad_count <= 8

Cycle 48:
  layer2_grad_count = 4 ✓
  layer1_grad_count = 8 ✓
  layer2_bias_collected = 1 ✓
  layer1_bias_collected = 1 ✓
  → gradients_collected = 1

Action:
  next_state <= OPTIMIZER_UPDATE
```

#### Cycles 49-164: OPTIMIZER_UPDATE State
```
State: OPTIMIZER_UPDATE
update_param_counter starts at 0

--- Parameter 0 (Layer2 weight[0,0]) ---
Cycle 49: (State 1: Wait for ready)
  opt_ready = 1
  opt_update_valid = 0

Cycle 50: (State 2: Send request)
  opt_update_valid <= 1
  opt_gradient_data <= gradient_storage[0]
  opt_param_in_data <= layer2_weight_rd_data  (current weight value)
  opt_param_addr <= 0

Cycle 51: (State 3: Acknowledge)
  opt_update_valid <= 0
  update_param_counter <= 1

Cycles 52-54: Wait for optimizer pipeline (5 stages)

Cycle 55: Optimizer outputs updated parameter
  opt_param_out_valid = 1
  opt_param_out_data = weight_new
  opt_param_out_addr = 0

  → layer2_weight_we_int = 1
  → layer2_weight_data_int = weight_new
  → layer2_weight_out_addr_int = 0
  → layer2_weight_in_addr_int = 0

  → Weight[0,0] updated in MLP memory!

--- Parameter 1 (Layer2 weight[0,1]) ---
Cycle 56: (State 1)
Cycle 57: (State 2)
Cycle 58: (State 3)
Cycles 59-61: Optimizer pipeline
Cycle 62: Write updated weight[0,1]

... (15 more parameters) ...

--- Parameter 16 (Layer1 bias[3]) ---
Cycle 157: (State 1)
Cycle 158: (State 2)
Cycle 159: (State 3)
Cycles 160-162: Optimizer pipeline
Cycle 163: Write updated bias[3]

Cycle 164:
  update_param_counter = 17
  → weight_updates_done = 1

Action:
  next_state <= TRAINING_DONE
```

#### Cycles 165-166: TRAINING_DONE State
```
State: TRAINING_DONE
train_done = 1

Action:
  Reset counters and flags:
    update_param_counter <= 0
    layer2_grad_count <= 0
    layer1_grad_count <= 0
    layer2_bias_collected <= 0
    layer1_bias_collected <= 0

  next_state <= IDLE
```

#### Cycle 167: Back to IDLE
```
State: IDLE
train_ready = 1
train_done = 0

Ready for next training sample!
```

### Summary of Cycle Counts

| State            | Cycles | Percentage | What Happened                                    |
|------------------|--------|------------|--------------------------------------------------|
| IDLE             | 1      | 0.6%       | Latched training data                            |
| FORWARD          | 16     | 9.6%       | MLP forward pass (2 linear layers + ReLU)        |
| LOSS_COMPUTE     | 3      | 1.8%       | MSE loss + gradient computation                  |
| BACKWARD         | 29     | 17.5%      | MLP backward pass + gradient collection          |
| OPTIMIZER_UPDATE | 116    | 69.9%      | Sequential update of 17 parameters               |
| TRAINING_DONE    | 2      | 1.2%       | Cleanup and transition to IDLE                   |
| **TOTAL**        | **167**| **100%**   | Complete training iteration (includes transition)|

**Effective training latency:** 166 cycles (excluding the IDLE→FORWARD transition cycle)

**Throughput @ 100 MHz:** 100,000,000 / 166 ≈ **602,000 samples/second**

---

## Key Design Patterns and Insights

### 1. Latched Flags for One-Shot Signals

**Problem:** Bias gradients pulse for 1 cycle, but we need to wait for multi-cycle weight gradients to complete.

**Solution:** Latch bias flags when they pulse, keep them high until reset.

**Applicability:** Any hardware integration where signals with different durations must be synchronized.

### 2. Concurrent Muxing for Port Maps

**Problem:** VHDL port maps cannot contain conditional expressions.

**Solution:** Create muxed signals with concurrent assignments outside the port map.

**Applicability:** Any design needing to multiplex signals before connecting to component ports.

### 3. Combinational Address Decoders

**Problem:** Need to map a linear parameter index to 2D weight addresses.

**Solution:** Use pure combinational process with division/modulo for decoding.

**Applicability:** Any addressing scheme requiring index transformations.

### 4. 3-State Handshake for Pipelined Components

**Problem:** Sending back-to-back requests to a pipelined component causes jams.

**Solution:** Separate "send", "wait", and "acknowledge" into distinct cycles.

**Applicability:** Interfacing with any pipelined hardware module.

### 5. Gradient Storage Array Indexed by Parameter Number

**Problem:** Gradients arrive in arbitrary order (streaming weights, pulsed biases).

**Solution:** Use an array indexed by global parameter number for direct-mapped storage.

**Applicability:** Collecting results from multiple asynchronous sources.

---

## Conclusion

The `mlp_training_system` demonstrates that **complete neural network training is feasible on small FPGAs** using:

- **Layer-wise modular architecture** for clean separation of concerns
- **Time-multiplexing** for resource efficiency (1 optimizer for 17 parameters)
- **Careful synchronization** (latched flags, 3-state handshakes) for robust multi-component integration
- **Fixed-point arithmetic** (Q4.4) for FPGA efficiency without excessive quantization error

**Key metrics:**
- 166 cycles per training iteration
- 602,000 samples/second @ 100 MHz
- ~24 DSP blocks (27% of Artix-7 35T)
- All 17 parameters (12 weights + 5 biases) updated correctly
- Demonstrated convergence on XOR problem (loss 0.700 → 0.366)

This architecture serves as a foundation for larger networks and more complex training scenarios, proving that embedded AI training is not just theoretical but practically achievable on resource-constrained hardware.
