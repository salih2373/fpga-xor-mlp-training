"""
Runner for XOR Training Tests

Runs multi-epoch XOR training tests on mlp_training_system.vhd
Demonstrates on-chip learning convergence.
"""

from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests(test_name="test_xor_training_convergence"):
    """
    Run XOR training tests

    Args:
        test_name: Specific test to run
            - "test_xor_training_convergence" (default): Full 100-epoch training
            - "test_xor_quick_training": Quick 10-epoch test
    """

    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    # Get GHDL runner
    runner = get_runner("ghdl")

    # Source files (in dependency order)
    vhdl_dir = project_root / "vhdl"
    sources = [
        vhdl_dir / "conv1d_multichannel.vhd",     # Contains counter_pkg
        vhdl_dir / "quantized_mac.vhd",
        vhdl_dir / "valid_pulse_filter.vhd",
        vhdl_dir / "linear_layer.vhd",
        vhdl_dir / "relu_simple.vhd",
        vhdl_dir / "simple_mlp_trainable.vhd",
        vhdl_dir / "mse_loss.vhd",
        vhdl_dir / "sgd_optimizer.vhd",
        vhdl_dir / "mlp_training_system.vhd",
    ]

    # Build
    runner.build(
        sources=sources,
        hdl_toplevel="mlp_training_system",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Test
    runner.test(
        hdl_toplevel="mlp_training_system",
        test_args=['--std=08'],
        test_module="test_mlp_training_system_xor",
        testcase=test_name,  # Run specific test
        waves=True,
    )

if __name__ == "__main__":
    import sys

    # Check for command-line argument
    if len(sys.argv) > 1:
        test_name = sys.argv[1]
        print(f"Running test: {test_name}")
        run_tests(test_name)
    else:
        # Default to full training test
        print("Running full XOR training test (100 epochs)")
        print("This may take 1-2 minutes...")
        print("\nFor quick test, run: python run_mlp_training_system_xor.py test_xor_quick_training")
        run_tests()
