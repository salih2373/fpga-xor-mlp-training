-- ============================================================================
-- Trainable Multi-Layer Perceptron (MLP) with Backward Pass
-- ============================================================================
-- Architecture: Input → Linear1 → ReLU → Linear2 → Output
--
-- Network Structure:
--   Layer 1: Linear(4 → 8) with ReLU activation
--   Layer 2: Linear(8 → 2) (output layer, no activation)
--
-- Training Support:
--   - Forward pass: Computes predictions
--   - Backward pass: Computes gradients (chained: Linear2 → ReLU → Linear1)
--   - Gradient outputs: Ready for SGD optimizer
--
-- ============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;

entity simple_mlp_trainable is
    generic(
        -- Network architecture
        INPUT_SIZE    : integer := 4;   -- Input features
        HIDDEN_SIZE   : integer := 8;   -- Hidden layer neurons
        OUTPUT_SIZE   : integer := 2;   -- Output classes

        -- Data widths
        INPUT_WIDTH   : integer := 8;   -- Input bit width
        HIDDEN_WIDTH  : integer := 8;   -- Hidden layer bit width
        OUTPUT_WIDTH  : integer := 16;  -- Output bit width
        WEIGHT_WIDTH  : integer := 8;   -- Weight bit width
        ACCUM_WIDTH   : integer := 32;  -- MAC accumulator width

        -- Fixed-point configuration
        INPUT_FRAC_BITS  : integer := 4;
        WEIGHT_FRAC_BITS : integer := 4;
        OUTPUT_FRAC_BITS : integer := 4
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- ================================================================
        -- FORWARD PASS
        -- ================================================================

        -- Input interface
        input_vector  : in  std_logic_vector(INPUT_SIZE*INPUT_WIDTH-1 downto 0);
        input_valid   : in  std_logic;
        input_ready   : out std_logic;

        -- Weight loading interface for Layer 1 (write)
        layer1_weight_we   : in std_logic;
        layer1_weight_data : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_weight_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
        layer1_weight_in_addr  : in std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

        -- Weight reading interface for Layer 1 (read)
        layer1_weight_re   : in std_logic;
        layer1_weight_rd_data : out std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_weight_rd_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
        layer1_weight_rd_in_addr  : in std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

        -- Weight loading interface for Layer 2 (write)
        layer2_weight_we   : in std_logic;
        layer2_weight_data : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_weight_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
        layer2_weight_in_addr  : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Weight reading interface for Layer 2 (read)
        layer2_weight_re   : in std_logic;
        layer2_weight_rd_data : out std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_weight_rd_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
        layer2_weight_rd_in_addr  : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Bias loading interface for Layer 1 (write)
        layer1_bias_we       : in std_logic;
        layer1_bias_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_bias_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Bias reading interface for Layer 1 (read)
        layer1_bias_re       : in std_logic;
        layer1_bias_rd_data  : out std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_bias_rd_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Bias loading interface for Layer 2 (write)
        layer2_bias_we       : in std_logic;
        layer2_bias_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_bias_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

        -- Bias reading interface for Layer 2 (read)
        layer2_bias_re       : in std_logic;
        layer2_bias_rd_data  : out std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_bias_rd_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

        -- Output interface
        output_vector : out std_logic_vector(OUTPUT_SIZE*OUTPUT_WIDTH-1 downto 0);
        output_valid  : out std_logic;
        output_ready  : out std_logic;

        -- ================================================================
        -- BACKWARD PASS
        -- ================================================================

        -- Gradient input from loss function (∂Loss/∂output)
        grad_output_vector : in std_logic_vector(OUTPUT_SIZE*OUTPUT_WIDTH-1 downto 0);
        grad_output_valid  : in std_logic;

        -- Layer 2 gradients (for optimizer)
        layer2_grad_weight_valid : out std_logic;
        layer2_grad_weight_data  : out std_logic_vector(OUTPUT_WIDTH-1 downto 0);
        layer2_grad_weight_out_addr : out std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
        layer2_grad_weight_in_addr  : out std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
        layer2_grad_bias_vector  : out std_logic_vector(OUTPUT_SIZE*OUTPUT_WIDTH-1 downto 0);
        layer2_grad_bias_valid   : out std_logic;

        -- Layer 1 gradients (for optimizer)
        layer1_grad_weight_valid : out std_logic;
        layer1_grad_weight_data  : out std_logic_vector(HIDDEN_WIDTH-1 downto 0);
        layer1_grad_weight_out_addr : out std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
        layer1_grad_weight_in_addr  : out std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);
        layer1_grad_bias_vector  : out std_logic_vector(HIDDEN_SIZE*HIDDEN_WIDTH-1 downto 0);
        layer1_grad_bias_valid   : out std_logic;

        -- Backward pass status
        backward_ready : out std_logic
    );
end simple_mlp_trainable;

architecture behavioral of simple_mlp_trainable is

    -- ========================================================================
    -- Forward Pass Signals
    -- ========================================================================

    -- Layer 1 (Linear) signals
    signal layer1_output       : std_logic_vector(HIDDEN_SIZE*HIDDEN_WIDTH-1 downto 0);
    signal layer1_output_valid : std_logic;
    signal layer1_ready        : std_logic;

    -- Valid pulse filter signals (Layer1 -> ReLU)
    signal layer1_output_valid_pulse : std_logic;

    -- ReLU signals
    signal relu_output       : std_logic_vector(HIDDEN_SIZE*HIDDEN_WIDTH-1 downto 0);
    signal relu_output_valid : std_logic;

    -- Layer 2 (Linear) signals
    signal layer2_ready : std_logic;

    -- Internal control signals
    signal layer1_input_valid_gated : std_logic;

    -- ========================================================================
    -- Backward Pass Signals
    -- ========================================================================
    -- NOTE: Layer2 gradients are OUTPUT_WIDTH, Layer1 gradients are HIDDEN_WIDTH

    -- Layer 2 backward signals
    signal layer2_backward_trigger : std_logic;
    signal layer2_grad_input_vector : std_logic_vector(HIDDEN_SIZE*OUTPUT_WIDTH-1 downto 0);
    signal layer2_grad_input_valid  : std_logic;
    signal layer2_backward_ready    : std_logic;

    -- ReLU backward signals (width conversion happens here)
    signal relu_grad_output_converted : std_logic_vector(HIDDEN_SIZE*HIDDEN_WIDTH-1 downto 0);
    signal relu_grad_input_vector : std_logic_vector(HIDDEN_SIZE*HIDDEN_WIDTH-1 downto 0);
    signal relu_grad_input_valid  : std_logic;

    -- Layer 1 backward signals
    signal layer1_backward_trigger : std_logic;
    signal layer1_grad_input_vector : std_logic_vector(INPUT_SIZE*HIDDEN_WIDTH-1 downto 0);
    signal layer1_grad_input_valid  : std_logic;
    signal layer1_backward_ready    : std_logic;

begin

    -- ========================================================================
    -- WIDTH CONVERSION FOR GRADIENTS
    -- ========================================================================
    -- Convert Layer2's grad_input (OUTPUT_WIDTH=16) to ReLU's grad_output (HIDDEN_WIDTH=8)
    -- Truncate by taking lower HIDDEN_WIDTH bits from each channel
    gen_grad_width_convert: for i in 0 to HIDDEN_SIZE-1 generate
        relu_grad_output_converted((i+1)*HIDDEN_WIDTH-1 downto i*HIDDEN_WIDTH) <=
            layer2_grad_input_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH + (OUTPUT_WIDTH-HIDDEN_WIDTH));
    end generate;

    -- ========================================================================
    -- FORWARD PASS
    -- ========================================================================

    -- ========================================================================
    -- Layer 1: Linear (Input → Hidden)
    -- ========================================================================
    layer1_linear: entity work.linear_layer
        generic map(
            INPUT_SIZE       => INPUT_SIZE,
            OUTPUT_SIZE      => HIDDEN_SIZE,
            INPUT_WIDTH      => INPUT_WIDTH,
            WEIGHT_WIDTH     => WEIGHT_WIDTH,
            OUTPUT_WIDTH     => HIDDEN_WIDTH,  -- Use HIDDEN_WIDTH for forward pass
            ACCUM_WIDTH      => ACCUM_WIDTH,
            INPUT_FRAC_BITS  => INPUT_FRAC_BITS,
            WEIGHT_FRAC_BITS => WEIGHT_FRAC_BITS,
            OUTPUT_FRAC_BITS => OUTPUT_FRAC_BITS,
            ENABLE_BACKWARD_G => true  -- Enable backward pass
        )
        port map(
            clk         => clk,
            rst         => rst,

            -- Forward pass
            input_vector => input_vector,
            input_valid  => layer1_input_valid_gated,
            output_vector => layer1_output,
            output_valid  => layer1_output_valid,
            ready         => layer1_ready,

            -- Weight loading
            weight_we       => layer1_weight_we,
            weight_data     => layer1_weight_data,
            weight_out_addr => layer1_weight_out_addr,
            weight_in_addr  => layer1_weight_in_addr,

            -- Weight reading
            weight_re          => layer1_weight_re,
            weight_rd_data     => layer1_weight_rd_data,
            weight_rd_out_addr => layer1_weight_rd_out_addr,
            weight_rd_in_addr  => layer1_weight_rd_in_addr,

            -- Bias loading
            bias_we         => layer1_bias_we,
            bias_data       => layer1_bias_data,
            bias_out_addr   => layer1_bias_out_addr,

            -- Bias reading
            bias_re         => layer1_bias_re,
            bias_rd_data    => layer1_bias_rd_data,
            bias_rd_out_addr => layer1_bias_rd_out_addr,

            -- Backward pass
            backward_trigger     => layer1_backward_trigger,
            grad_output_vector   => relu_grad_input_vector,
            grad_output_valid    => relu_grad_input_valid,
            grad_input_vector    => layer1_grad_input_vector,
            grad_input_valid     => layer1_grad_input_valid,
            grad_weight_valid    => layer1_grad_weight_valid,
            grad_weight_data     => layer1_grad_weight_data,
            grad_weight_out_addr => layer1_grad_weight_out_addr,
            grad_weight_in_addr  => layer1_grad_weight_in_addr,
            grad_bias_vector     => layer1_grad_bias_vector,
            grad_bias_valid      => layer1_grad_bias_valid,
            backward_ready       => layer1_backward_ready
        );

    -- ========================================================================
    -- Valid Pulse Filter (Layer1 → ReLU)
    -- ========================================================================
    -- Convert Layer1's multi-cycle valid signal to single-cycle pulse
    -- This prevents Layer2 from getting stuck waiting for valid to drop
    layer1_valid_filter: entity work.valid_pulse_filter
        port map(
            clk       => clk,
            rst       => rst,
            valid_in  => layer1_output_valid,
            valid_out => layer1_output_valid_pulse
        );

    -- ========================================================================
    -- ReLU Activation (Combinational)
    -- ========================================================================
    relu1: entity work.relu_simple
        generic map(
            NUM_CHANNELS => HIDDEN_SIZE,
            DATA_WIDTH   => HIDDEN_WIDTH,
            FRAC_BITS    => OUTPUT_FRAC_BITS
        )
        port map(
            clk       => clk,
            rst       => rst,

            -- Forward pass (using pulsed valid signal)
            data_in   => layer1_output,
            valid_in  => layer1_output_valid_pulse,  -- Use pulsed version!
            data_out  => relu_output,
            valid_out => relu_output_valid,

            -- Backward pass (uses converted gradients)
            grad_output_data  => relu_grad_output_converted,
            grad_output_valid => layer2_grad_input_valid,
            grad_input_data   => relu_grad_input_vector,
            grad_input_valid  => relu_grad_input_valid
        );

    -- ========================================================================
    -- Layer 2: Linear (Hidden → Output)
    -- ========================================================================
    layer2_linear: entity work.linear_layer
        generic map(
            INPUT_SIZE       => HIDDEN_SIZE,
            OUTPUT_SIZE      => OUTPUT_SIZE,
            INPUT_WIDTH      => HIDDEN_WIDTH,
            WEIGHT_WIDTH     => WEIGHT_WIDTH,
            OUTPUT_WIDTH     => OUTPUT_WIDTH,
            ACCUM_WIDTH      => ACCUM_WIDTH,
            INPUT_FRAC_BITS  => OUTPUT_FRAC_BITS,
            WEIGHT_FRAC_BITS => WEIGHT_FRAC_BITS,
            OUTPUT_FRAC_BITS => OUTPUT_FRAC_BITS,
            ENABLE_BACKWARD_G => true  -- Enable backward pass
        )
        port map(
            clk         => clk,
            rst         => rst,

            -- Forward pass
            input_vector => relu_output,
            input_valid  => relu_output_valid,
            output_vector => output_vector,
            output_valid  => output_valid,
            ready         => layer2_ready,

            -- Weight loading
            weight_we       => layer2_weight_we,
            weight_data     => layer2_weight_data,
            weight_out_addr => layer2_weight_out_addr,
            weight_in_addr  => layer2_weight_in_addr,

            -- Weight reading
            weight_re          => layer2_weight_re,
            weight_rd_data     => layer2_weight_rd_data,
            weight_rd_out_addr => layer2_weight_rd_out_addr,
            weight_rd_in_addr  => layer2_weight_rd_in_addr,

            -- Bias loading
            bias_we         => layer2_bias_we,
            bias_data       => layer2_bias_data,
            bias_out_addr   => layer2_bias_out_addr,

            -- Bias reading
            bias_re         => layer2_bias_re,
            bias_rd_data    => layer2_bias_rd_data,
            bias_rd_out_addr => layer2_bias_rd_out_addr,

            -- Backward pass
            backward_trigger     => layer2_backward_trigger,
            grad_output_vector   => grad_output_vector,
            grad_output_valid    => grad_output_valid,
            grad_input_vector    => layer2_grad_input_vector,
            grad_input_valid     => layer2_grad_input_valid,
            grad_weight_valid    => layer2_grad_weight_valid,
            grad_weight_data     => layer2_grad_weight_data,
            grad_weight_out_addr => layer2_grad_weight_out_addr,
            grad_weight_in_addr  => layer2_grad_weight_in_addr,
            grad_bias_vector     => layer2_grad_bias_vector,
            grad_bias_valid      => layer2_grad_bias_valid,
            backward_ready       => layer2_backward_ready
        );

    -- ========================================================================
    -- Flow Control Logic
    -- ========================================================================

    -- Forward pass control
    input_ready <= layer1_ready;
    layer1_input_valid_gated <= input_valid and layer1_ready;
    output_ready <= layer2_ready;

    -- Backward pass control
    -- Layer 2 starts backward when grad_output is valid
    layer2_backward_trigger <= grad_output_valid;

    -- Layer 1 starts backward when ReLU gradient is valid
    layer1_backward_trigger <= relu_grad_input_valid;

    -- Backward ready when both layers are ready
    backward_ready <= layer1_backward_ready and layer2_backward_ready;

end behavioral;
