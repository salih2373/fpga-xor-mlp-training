# FPGA XOR MLP Training

**A complete neural network that learns XOR from scratch on FPGA hardware** — forward pass, backpropagation, and SGD weight updates, all in synthesizable VHDL.

This project demonstrates that an FPGA can autonomously train a multi-layer perceptron (MLP) to solve the XOR problem, achieving **100% accuracy** with loss converging from 0.250 to 0.000 over 100 training epochs.

## Architecture

```
                    ┌─────────────────────────────────┐
                    │       MLP Training System        │
                    │                                  │
  Input (2)  ──────►  Linear(2→4) ──► ReLU(4) ──► Linear(4→1)  ──────► Output (1)
                    │       ▲                              │       │
                    │       │         Backward Pass        │       │
                    │       └──────────────────────────────┘       │
                    │                                              │
  Target     ──────►  MSE Loss ──► SGD Optimizer ──► Weight Update │
                    │                                              │
                    └──────────────────────────────────────────────┘
```

**Components:**
- **Linear layers** — Parallel MAC units with full backward pass (grad_input, grad_weight, grad_bias)
- **ReLU activation** — Combinational forward + backward with activation mask
- **MSE loss** — `loss = (pred - target)^2`, `grad = 2(pred - target)`
- **SGD optimizer** — `w_new = w_old - lr * gradient`

## Results

| Metric | Value |
|--------|-------|
| Architecture | 2 → 4 → 1 (13 trainable parameters) |
| Training epochs | 100 |
| Final accuracy | **100%** (4/4 XOR patterns) |
| Initial loss | 0.250 |
| Final loss | **0.000** |
| Arithmetic | Q8.8 fixed-point (16-bit) |
| Gradient validation | **< 0.1% error** vs PyTorch autograd |

**Final predictions after training:**

| Input | Target | Prediction |
|-------|--------|------------|
| [0, 0] | 0 | 0.000 |
| [0, 1] | 1 | 0.996 |
| [1, 0] | 1 | 0.996 |
| [1, 1] | 0 | 0.004 |

## How It Works

### Fixed-Point Arithmetic (Q8.8)

All computations use 16-bit fixed-point numbers with 8 integer and 8 fractional bits:
- Range: -128.0 to +127.996
- Resolution: 1/256 = 0.00390625
- Multiplications produce 32-bit intermediate results, rounded back to 16-bit with saturation

### Training Loop (Per Epoch)

1. **Forward pass** — Stream inputs through Linear → ReLU → Linear
2. **Loss computation** — MSE loss and gradient calculated combinationally
3. **Backward pass** — Gradients flow backwards: Linear BWD → ReLU BWD → Linear BWD
4. **Weight update** — SGD optimizer applies `w -= lr * grad` to all 13 parameters

### Hardware Resources

| Component | MACs | Multipliers |
|-----------|------|-------------|
| Linear(2→4) forward | 4 | — |
| Linear(2→4) backward | 2 | 8 |
| Linear(4→1) forward | 1 | — |
| Linear(4→1) backward | 4 | 4 |
| **Total** | **11** | **12** |

## Quick Start

### Prerequisites

- [GHDL](https://ghdl.readthedocs.io/) (VHDL simulator)
- Python 3.8+

### Install & Run

```bash
# Install Python dependencies
pip install -r requirements.txt

# Run XOR training (100 epochs, ~1-2 min)
python tests/run_mlp_training_system_xor.py

# Run quick test (10 epochs)
python tests/run_mlp_training_system_xor.py test_xor_quick_training
```

### View Waveforms

```bash
gtkwave sim_build/mlp_training_system.ghw
```

## Project Structure

```
fpga-xor-mlp-training/
├── vhdl/
│   ├── conv1d_multichannel.vhd        # Package dependency (counter_pkg)
│   ├── quantized_mac.vhd              # Fixed-point MAC with rounding/saturation
│   ├── linear_layer.vhd               # FC layer with forward + backward pass
│   ├── relu_simple.vhd                # ReLU with activation mask for backward
│   ├── simple_mlp_trainable.vhd       # 2-layer MLP with backpropagation
│   ├── mse_loss.vhd                   # Mean squared error loss
│   ├── sgd_optimizer.vhd              # Stochastic gradient descent
│   ├── mlp_training_system.vhd        # Top-level training orchestrator
│   └── valid_pulse_filter.vhd         # Utility: multi-cycle to single-cycle valid
├── tests/
│   ├── test_mlp_training_system_xor.py    # XOR training test (cocotb)
│   └── run_mlp_training_system_xor.py     # Test runner
├── docs/
│   ├── COMPLETE_TRAINING_SYSTEM_ARCHITECTURE.md
│   └── TRAINING_COMPONENTS_ARCHITECTURE.md
├── requirements.txt
└── .gitignore
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| VHDL (IEEE 2008) | Hardware description |
| GHDL | Open-source VHDL simulator |
| cocotb | Python-based hardware testbench |
| NumPy | Reference computations |
| GTKWave | Waveform viewer |

## Background

This project is part of a Master's thesis on time-multiplexed neural network training for embedded FPGAs. The goal is to demonstrate that neural networks can be trained entirely in hardware using fixed-point arithmetic, without any software intervention during training.

## License

MIT