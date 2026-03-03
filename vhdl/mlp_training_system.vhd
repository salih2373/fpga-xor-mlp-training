--------------------------------------------------------------------------------
-- MLP Training System
--
-- Complete training pipeline integrating:
--   1. Trainable MLP (forward + backward pass)
--   2. MSE Loss (loss computation + gradient)
--   3. SGD Optimizer (weight updates)
--
-- Demonstrates end-to-end on-chip training for FPGAs
--
-- Author: [Thesis Project]
-- Date: 2025-11-13
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;  -- For clog2 function

entity mlp_training_system is
    generic(
        -- Network architecture (XOR problem: 2→4→1)
        INPUT_SIZE    : integer := 2;   -- XOR has 2 inputs
        HIDDEN_SIZE   : integer := 4;   -- Small hidden layer
        OUTPUT_SIZE   : integer := 1;   -- Binary classification

        -- Data widths
        DATA_WIDTH    : integer := 16;  -- General data width
        WEIGHT_WIDTH  : integer := 16;  -- Weight bit width
        GRAD_WIDTH    : integer := 16;  -- Gradient bit width
        LOSS_WIDTH    : integer := 32;  -- Loss value width (needs more precision)

        -- Fixed-point configuration
        FRAC_BITS     : integer := 8;   -- Fractional bits for data/weights/gradients (Q8.8 precision)
        LOSS_FRAC_BITS: integer := 8;   -- Fractional bits for loss (higher precision)
        LR_FRAC_BITS  : integer := 8;   -- Fractional bits for learning rate

        -- Training parameters
        LEARNING_RATE : integer := 25   -- Learning rate: 25/256 ≈ 0.0977 (best empirical result)
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- ================================================================
        -- TRAINING INTERFACE
        -- ================================================================

        -- Training data input
        train_input   : in  std_logic_vector(INPUT_SIZE*DATA_WIDTH-1 downto 0);
        train_target  : in  std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
        train_valid   : in  std_logic;   -- Start training iteration
        train_ready   : out std_logic;   -- Ready for next sample

        -- Training outputs
        train_loss       : out std_logic_vector(LOSS_WIDTH-1 downto 0);
        train_loss_valid : out std_logic;
        train_done       : out std_logic;  -- Training iteration complete

        -- ================================================================
        -- INFERENCE INTERFACE (optional - for testing after training)
        -- ================================================================

        -- Inference input
        infer_input   : in  std_logic_vector(INPUT_SIZE*DATA_WIDTH-1 downto 0);
        infer_valid   : in  std_logic;
        infer_ready   : out std_logic;

        -- Inference output
        infer_output  : out std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
        infer_output_valid : out std_logic;

        -- ================================================================
        -- WEIGHT INITIALIZATION INTERFACE
        -- ================================================================

        -- Layer 1 weight loading
        layer1_weight_we       : in std_logic;
        layer1_weight_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_weight_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
        layer1_weight_in_addr  : in std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

        -- Layer 2 weight loading
        layer2_weight_we       : in std_logic;
        layer2_weight_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_weight_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
        layer2_weight_in_addr  : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Layer 1 bias loading
        layer1_bias_we       : in std_logic;
        layer1_bias_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer1_bias_out_addr : in std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

        -- Layer 2 bias loading
        layer2_bias_we       : in std_logic;
        layer2_bias_data     : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        layer2_bias_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

        -- ================================================================
        -- DEBUG/MONITORING (optional)
        -- ================================================================

        debug_state : out std_logic_vector(3 downto 0)  -- Current training state
    );
end mlp_training_system;

architecture behavioral of mlp_training_system is

    -- ========================================================================
    -- NOTE: Using direct instantiation (VHDL-2008 style) instead of components
    -- This automatically uses the correct interface from the entity
    -- ========================================================================

    -- ========================================================================
    -- TRAINING STATE MACHINE
    -- ========================================================================

    type state_t is (
        IDLE,               -- Waiting for training sample
        FORWARD,            -- MLP forward pass
        LOSS_COMPUTE,       -- Compute loss and gradient
        BACKWARD,           -- MLP backward pass (compute gradients)
        OPTIMIZER_UPDATE,   -- Update weights using optimizer
        TRAINING_DONE       -- Training iteration complete
    );

    signal state, next_state : state_t;

    -- ========================================================================
    -- INTERNAL SIGNALS
    -- ========================================================================

    -- MLP signals
    signal mlp_input_vector  : std_logic_vector(INPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal mlp_input_valid   : std_logic;
    signal mlp_input_ready   : std_logic;
    signal mlp_output_vector : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal mlp_output_valid  : std_logic;
    signal mlp_output_ready  : std_logic;

    -- Loss signals
    signal loss_prediction   : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal loss_target       : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal loss_compute_valid: std_logic;
    signal loss_value_int    : std_logic_vector(LOSS_WIDTH-1 downto 0);
    signal loss_valid_int    : std_logic;
    signal loss_grad_vector  : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal loss_grad_valid   : std_logic;
    signal loss_ready        : std_logic;

    -- Backward pass signals
    signal mlp_grad_output_vector : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal mlp_grad_output_valid  : std_logic;
    signal mlp_backward_ready     : std_logic;

    -- Gradient collection signals
    -- Layer 1: HIDDEN_SIZE × INPUT_SIZE weights + HIDDEN_SIZE biases
    constant LAYER1_WEIGHTS : integer := HIDDEN_SIZE * INPUT_SIZE;
    constant LAYER1_BIASES  : integer := HIDDEN_SIZE;
    constant LAYER1_PARAMS  : integer := LAYER1_WEIGHTS + LAYER1_BIASES;

    -- Layer 2: OUTPUT_SIZE × HIDDEN_SIZE weights + OUTPUT_SIZE biases
    constant LAYER2_WEIGHTS : integer := OUTPUT_SIZE * HIDDEN_SIZE;
    constant LAYER2_BIASES  : integer := OUTPUT_SIZE;
    constant LAYER2_PARAMS  : integer := LAYER2_WEIGHTS + LAYER2_BIASES;

    -- Total parameters (for this network: (4*2+4) + (1*4+1) = 8+4 + 4+1 = 17)
    constant TOTAL_PARAMS : integer := LAYER1_PARAMS + LAYER2_PARAMS;

    -- Maximum params for address width (use a safe upper bound)
    constant MAX_PARAMS_ADDR : integer := 64;  -- Safe upper bound for clog2

    -- Gradient storage arrays (indexed by parameter number)
    type grad_array_t is array (0 to TOTAL_PARAMS-1) of std_logic_vector(GRAD_WIDTH-1 downto 0);
    signal gradient_storage : grad_array_t;

    -- Gradient collection signals from MLP
    signal layer2_grad_weight_valid_int : std_logic;
    signal layer2_grad_weight_data_int  : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal layer2_grad_weight_out_addr_int : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
    signal layer2_grad_weight_in_addr_int  : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
    signal layer2_grad_bias_vector_int  : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal layer2_grad_bias_valid_int   : std_logic;

    signal layer1_grad_weight_valid_int : std_logic;
    signal layer1_grad_weight_data_int  : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal layer1_grad_weight_out_addr_int : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
    signal layer1_grad_weight_in_addr_int  : std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);
    signal layer1_grad_bias_vector_int  : std_logic_vector(HIDDEN_SIZE*DATA_WIDTH-1 downto 0);
    signal layer1_grad_bias_valid_int   : std_logic;

    -- Gradient collection counters and flags
    signal layer2_grad_count : integer range 0 to LAYER2_WEIGHTS := 0;
    signal layer1_grad_count : integer range 0 to LAYER1_WEIGHTS := 0;
    signal layer2_bias_collected : std_logic;
    signal layer1_bias_collected : std_logic;
    signal gradients_collected : std_logic;

    -- Optimizer signals
    signal opt_gradient_data  : std_logic_vector(GRAD_WIDTH-1 downto 0);
    signal opt_param_in_data  : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal opt_param_addr     : std_logic_vector(clog2(MAX_PARAMS_ADDR)-1 downto 0);
    signal opt_update_valid   : std_logic;
    signal opt_param_out_data : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal opt_param_out_addr : std_logic_vector(clog2(MAX_PARAMS_ADDR)-1 downto 0);
    signal opt_param_out_valid: std_logic;
    signal opt_ready          : std_logic;

    -- Weight update control
    signal update_param_counter : integer range 0 to TOTAL_PARAMS := 0;
    signal weight_updates_done  : std_logic;

    -- Weight loading control signals (internal muxed with external)
    signal layer1_weight_we_int       : std_logic;
    signal layer1_weight_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_weight_out_addr_int : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
    signal layer1_weight_in_addr_int  : std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

    signal layer2_weight_we_int       : std_logic;
    signal layer2_weight_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_weight_out_addr_int : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
    signal layer2_weight_in_addr_int  : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    -- Bias loading control signals (internal from optimizer)
    signal layer1_bias_we_int       : std_logic;
    signal layer1_bias_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_bias_out_addr_int : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    signal layer2_bias_we_int       : std_logic;
    signal layer2_bias_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_bias_out_addr_int : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

    -- Muxed bias loading signals (external OR optimizer)
    signal layer1_bias_we_muxed       : std_logic;
    signal layer1_bias_data_muxed     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_bias_out_addr_muxed : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    signal layer2_bias_we_muxed       : std_logic;
    signal layer2_bias_data_muxed     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_bias_out_addr_muxed : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

    -- Muxed weight loading signals (external OR optimizer)
    signal layer1_weight_we_muxed       : std_logic;
    signal layer1_weight_data_muxed     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_weight_out_addr_muxed : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
    signal layer1_weight_in_addr_muxed  : std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

    signal layer2_weight_we_muxed       : std_logic;
    signal layer2_weight_data_muxed     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_weight_out_addr_muxed : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
    signal layer2_weight_in_addr_muxed  : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    -- Weight read signals (for optimizer readback)
    signal layer1_weight_re            : std_logic;
    signal layer1_weight_rd_data       : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_weight_rd_out_addr   : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);
    signal layer1_weight_rd_in_addr    : std_logic_vector(clog2(INPUT_SIZE)-1 downto 0);

    signal layer2_weight_re            : std_logic;
    signal layer2_weight_rd_data       : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_weight_rd_out_addr   : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);
    signal layer2_weight_rd_in_addr    : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    -- Bias read signals (for optimizer readback)
    signal layer1_bias_re              : std_logic;
    signal layer1_bias_rd_data         : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer1_bias_rd_out_addr     : std_logic_vector(clog2(HIDDEN_SIZE)-1 downto 0);

    signal layer2_bias_re              : std_logic;
    signal layer2_bias_rd_data         : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal layer2_bias_rd_out_addr     : std_logic_vector(clog2(OUTPUT_SIZE)-1 downto 0);

    -- Latched training data
    signal latched_input  : std_logic_vector(INPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal latched_target : std_logic_vector(OUTPUT_SIZE*DATA_WIDTH-1 downto 0);

begin

    -- ========================================================================
    -- COMPONENT INSTANTIATIONS
    -- ========================================================================

    -- MLP (forward + backward) - direct instantiation
    mlp_inst: entity work.simple_mlp_trainable
        generic map(
            INPUT_SIZE       => INPUT_SIZE,
            HIDDEN_SIZE      => HIDDEN_SIZE,
            OUTPUT_SIZE      => OUTPUT_SIZE,
            INPUT_WIDTH      => DATA_WIDTH,
            HIDDEN_WIDTH     => DATA_WIDTH,
            OUTPUT_WIDTH     => DATA_WIDTH,
            WEIGHT_WIDTH     => WEIGHT_WIDTH,
            ACCUM_WIDTH      => 32,
            INPUT_FRAC_BITS  => FRAC_BITS,
            WEIGHT_FRAC_BITS => FRAC_BITS,
            OUTPUT_FRAC_BITS => FRAC_BITS
        )
        port map(
            clk => clk,
            rst => rst,
            -- Forward pass
            input_vector  => mlp_input_vector,
            input_valid   => mlp_input_valid,
            input_ready   => mlp_input_ready,
            output_vector => mlp_output_vector,
            output_valid  => mlp_output_valid,
            output_ready  => mlp_output_ready,
            -- Weight loading (using muxed signals)
            layer1_weight_we       => layer1_weight_we_muxed,
            layer1_weight_data     => layer1_weight_data_muxed,
            layer1_weight_out_addr => layer1_weight_out_addr_muxed,
            layer1_weight_in_addr  => layer1_weight_in_addr_muxed,
            layer2_weight_we       => layer2_weight_we_muxed,
            layer2_weight_data     => layer2_weight_data_muxed,
            layer2_weight_out_addr => layer2_weight_out_addr_muxed,
            layer2_weight_in_addr  => layer2_weight_in_addr_muxed,
            -- Weight reading
            layer1_weight_re          => layer1_weight_re,
            layer1_weight_rd_data     => layer1_weight_rd_data,
            layer1_weight_rd_out_addr => layer1_weight_rd_out_addr,
            layer1_weight_rd_in_addr  => layer1_weight_rd_in_addr,
            layer2_weight_re          => layer2_weight_re,
            layer2_weight_rd_data     => layer2_weight_rd_data,
            layer2_weight_rd_out_addr => layer2_weight_rd_out_addr,
            layer2_weight_rd_in_addr  => layer2_weight_rd_in_addr,
            -- Bias loading (using muxed signals)
            layer1_bias_we       => layer1_bias_we_muxed,
            layer1_bias_data     => layer1_bias_data_muxed,
            layer1_bias_out_addr => layer1_bias_out_addr_muxed,
            layer2_bias_we       => layer2_bias_we_muxed,
            layer2_bias_data     => layer2_bias_data_muxed,
            layer2_bias_out_addr => layer2_bias_out_addr_muxed,
            -- Bias reading
            layer1_bias_re          => layer1_bias_re,
            layer1_bias_rd_data     => layer1_bias_rd_data,
            layer1_bias_rd_out_addr => layer1_bias_rd_out_addr,
            layer2_bias_re          => layer2_bias_re,
            layer2_bias_rd_data     => layer2_bias_rd_data,
            layer2_bias_rd_out_addr => layer2_bias_rd_out_addr,
            -- Backward pass
            grad_output_vector => mlp_grad_output_vector,
            grad_output_valid  => mlp_grad_output_valid,
            layer2_grad_weight_valid => layer2_grad_weight_valid_int,
            layer2_grad_weight_data  => layer2_grad_weight_data_int,
            layer2_grad_weight_out_addr => layer2_grad_weight_out_addr_int,
            layer2_grad_weight_in_addr  => layer2_grad_weight_in_addr_int,
            layer2_grad_bias_vector  => layer2_grad_bias_vector_int,
            layer2_grad_bias_valid   => layer2_grad_bias_valid_int,
            layer1_grad_weight_valid => layer1_grad_weight_valid_int,
            layer1_grad_weight_data  => layer1_grad_weight_data_int,
            layer1_grad_weight_out_addr => layer1_grad_weight_out_addr_int,
            layer1_grad_weight_in_addr  => layer1_grad_weight_in_addr_int,
            layer1_grad_bias_vector  => layer1_grad_bias_vector_int,
            layer1_grad_bias_valid   => layer1_grad_bias_valid_int,
            backward_ready => mlp_backward_ready
        );

    -- MSE Loss - direct instantiation
    loss_inst: entity work.mse_loss
        generic map(
            NUM_OUTPUTS    => OUTPUT_SIZE,
            DATA_WIDTH     => DATA_WIDTH,
            LOSS_WIDTH     => LOSS_WIDTH,
            ACCUM_WIDTH    => 48,
            DATA_FRAC_BITS => FRAC_BITS,
            LOSS_FRAC_BITS => LOSS_FRAC_BITS,
            COMPUTE_LOSS_G => true
        )
        port map(
            clk => clk,
            rst => rst,
            prediction_vector => loss_prediction,
            target_vector     => loss_target,
            compute_valid     => loss_compute_valid,
            loss_value        => loss_value_int,
            loss_valid        => loss_valid_int,
            grad_prediction_vector => loss_grad_vector,
            grad_valid        => loss_grad_valid,
            ready             => loss_ready
        );

    -- SGD Optimizer - direct instantiation
    optimizer_inst: entity work.sgd_optimizer
        generic map(
            MAX_PARAMS      => MAX_PARAMS_ADDR,  -- Use safe upper bound
            PARAM_WIDTH     => WEIGHT_WIDTH,
            GRAD_WIDTH      => GRAD_WIDTH,
            PARAM_FRAC_BITS => FRAC_BITS,
            GRAD_FRAC_BITS  => FRAC_BITS,
            LR_FRAC_BITS    => LR_FRAC_BITS,
            LEARNING_RATE   => LEARNING_RATE
        )
        port map(
            clk => clk,
            rst => rst,
            gradient_data  => opt_gradient_data,
            param_in_data  => opt_param_in_data,
            param_addr     => opt_param_addr,
            update_valid   => opt_update_valid,
            param_out_data  => opt_param_out_data,
            param_out_addr  => opt_param_out_addr,
            param_out_valid => opt_param_out_valid,
            ready => opt_ready
        );

    -- ========================================================================
    -- GRADIENT COLLECTION LOGIC
    -- ========================================================================
    -- Collect streaming gradients from MLP backward pass into storage array

    process(clk)
        variable grad_idx : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                layer2_grad_count <= 0;
                layer1_grad_count <= 0;
                layer2_bias_collected <= '0';
                layer1_bias_collected <= '0';
                gradients_collected <= '0';
                gradient_storage <= (others => (others => '0'));

            elsif state = BACKWARD then
                -- Collect Layer 2 weight gradients (streamed out one per cycle)
                if layer2_grad_weight_valid_int = '1' then
                    -- Calculate linear index: out_neuron × num_inputs + in_neuron
                    grad_idx := to_integer(unsigned(layer2_grad_weight_out_addr_int)) * HIDDEN_SIZE +
                                to_integer(unsigned(layer2_grad_weight_in_addr_int));
                    gradient_storage(grad_idx) <= layer2_grad_weight_data_int;
                    layer2_grad_count <= layer2_grad_count + 1;
                end if;

                -- Collect Layer 2 bias gradients (all at once as vector)
                if layer2_grad_bias_valid_int = '1' then
                    for i in 0 to OUTPUT_SIZE-1 loop
                        grad_idx := LAYER2_WEIGHTS + i;  -- Biases come after weights
                        gradient_storage(grad_idx) <=
                            layer2_grad_bias_vector_int((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH);
                    end loop;
                    layer2_bias_collected <= '1';  -- Latch that biases were collected
                end if;

                -- Collect Layer 1 weight gradients (streamed out one per cycle)
                if layer1_grad_weight_valid_int = '1' then
                    -- Calculate linear index: out_neuron × num_inputs + in_neuron
                    grad_idx := to_integer(unsigned(layer1_grad_weight_out_addr_int)) * INPUT_SIZE +
                                to_integer(unsigned(layer1_grad_weight_in_addr_int));
                    -- Offset by Layer 2 params
                    grad_idx := LAYER2_PARAMS + grad_idx;
                    gradient_storage(grad_idx) <= layer1_grad_weight_data_int;
                    layer1_grad_count <= layer1_grad_count + 1;
                end if;

                -- Collect Layer 1 bias gradients (all at once as vector)
                if layer1_grad_bias_valid_int = '1' then
                    for i in 0 to HIDDEN_SIZE-1 loop
                        grad_idx := LAYER2_PARAMS + LAYER1_WEIGHTS + i;  -- After Layer2 and Layer1 weights
                        gradient_storage(grad_idx) <=
                            layer1_grad_bias_vector_int((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH);
                    end loop;
                    layer1_bias_collected <= '1';  -- Latch that biases were collected
                end if;

                -- Check if all gradients collected (using latched flags for biases)
                if layer2_grad_count = LAYER2_WEIGHTS and
                   layer1_grad_count = LAYER1_WEIGHTS and
                   layer2_bias_collected = '1' and
                   layer1_bias_collected = '1' then
                    gradients_collected <= '1';
                end if;

            elsif state = IDLE then
                -- Reset for next iteration
                layer2_grad_count <= 0;
                layer1_grad_count <= 0;
                layer2_bias_collected <= '0';
                layer1_bias_collected <= '0';
                gradients_collected <= '0';
            end if;
        end if;
    end process;

    -- ========================================================================
    -- TRAINING STATE MACHINE
    -- ========================================================================

    -- State register
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= IDLE;
            else
                state <= next_state;
            end if;
        end if;
    end process;

    -- Next state logic and control signals
    process(state, train_valid, mlp_output_valid, loss_valid_int, loss_grad_valid,
            gradients_collected, opt_ready, weight_updates_done)
    begin
        -- Default assignments
        next_state <= state;
        mlp_input_valid <= '0';
        mlp_output_ready <= '0';
        loss_compute_valid <= '0';
        mlp_grad_output_valid <= '0';
        train_ready <= '0';
        train_done <= '0';

        case state is
            when IDLE =>
                train_ready <= '1';  -- Ready for training sample
                if train_valid = '1' then
                    -- Latch training data
                    next_state <= FORWARD;
                end if;

            when FORWARD =>
                -- Start MLP forward pass
                mlp_input_valid <= '1';
                if mlp_output_valid = '1' then
                    mlp_output_ready <= '1';  -- Accept output
                    next_state <= LOSS_COMPUTE;
                end if;

            when LOSS_COMPUTE =>
                -- Compute loss and gradient
                loss_compute_valid <= '1';
                if loss_grad_valid = '1' then
                    next_state <= BACKWARD;
                end if;

            when BACKWARD =>
                -- Trigger backward pass with loss gradient
                mlp_grad_output_valid <= '1';
                -- Wait for all gradients to be collected
                if gradients_collected = '1' then
                    next_state <= OPTIMIZER_UPDATE;
                end if;

            when OPTIMIZER_UPDATE =>
                -- Stream gradients to optimizer and apply weight updates
                -- Handled by separate process
                if weight_updates_done = '1' then
                    next_state <= TRAINING_DONE;
                end if;

            when TRAINING_DONE =>
                train_done <= '1';
                next_state <= IDLE;

        end case;
    end process;

    -- ========================================================================
    -- WEIGHT READBACK LOGIC (Combinational)
    -- ========================================================================
    -- Maps parameter counter to layer/weight address and reads current weight/bias
    -- Parameter layout (MUST match gradient collection order!):
    --   0..3:   Layer2 weights (1 output × 4 inputs = 4 weights)
    --   4:      Layer2 bias    (1 bias)
    --   5..12:  Layer1 weights (4 outputs × 2 inputs = 8 weights)
    --   13..16: Layer1 biases  (4 biases)

    process(update_param_counter, layer1_weight_rd_data, layer2_weight_rd_data,
            layer1_bias_rd_data, layer2_bias_rd_data)
        variable param_idx : integer;
        variable layer1_out_idx : integer;
        variable layer1_in_idx : integer;
        variable layer2_out_idx : integer;
        variable layer2_in_idx : integer;
        variable layer1_weight_idx : integer;
        variable layer2_weight_idx : integer;
    begin
        -- Default: disable all reads
        layer1_weight_re <= '0';
        layer2_weight_re <= '0';
        layer1_bias_re <= '0';
        layer2_bias_re <= '0';
        layer1_weight_rd_out_addr <= (others => '0');
        layer1_weight_rd_in_addr <= (others => '0');
        layer2_weight_rd_out_addr <= (others => '0');
        layer2_weight_rd_in_addr <= (others => '0');
        layer1_bias_rd_out_addr <= (others => '0');
        layer2_bias_rd_out_addr <= (others => '0');
        opt_param_in_data <= (others => '0');

        param_idx := update_param_counter;

        if param_idx < LAYER2_WEIGHTS then
            -- Layer 2 weights (0..3)
            layer2_weight_re <= '1';
            layer2_out_idx := param_idx / HIDDEN_SIZE;  -- Which output neuron
            layer2_in_idx := param_idx mod HIDDEN_SIZE;  -- Which input connection
            layer2_weight_rd_out_addr <= std_logic_vector(to_unsigned(layer2_out_idx, clog2(OUTPUT_SIZE)));
            layer2_weight_rd_in_addr <= std_logic_vector(to_unsigned(layer2_in_idx, clog2(HIDDEN_SIZE)));
            opt_param_in_data <= layer2_weight_rd_data;

        elsif param_idx < LAYER2_PARAMS then
            -- Layer 2 bias (4)
            layer2_bias_re <= '1';
            layer2_bias_rd_out_addr <= (others => '0');  -- Only 1 output neuron
            opt_param_in_data <= layer2_bias_rd_data;

        elsif param_idx < (LAYER2_PARAMS + LAYER1_WEIGHTS) then
            -- Layer 1 weights (5..12)
            layer1_weight_re <= '1';
            layer1_weight_idx := param_idx - LAYER2_PARAMS;  -- Remove offset
            layer1_out_idx := layer1_weight_idx / INPUT_SIZE;  -- Which output neuron
            layer1_in_idx := layer1_weight_idx mod INPUT_SIZE;  -- Which input connection
            layer1_weight_rd_out_addr <= std_logic_vector(to_unsigned(layer1_out_idx, clog2(HIDDEN_SIZE)));
            layer1_weight_rd_in_addr <= std_logic_vector(to_unsigned(layer1_in_idx, clog2(INPUT_SIZE)));
            opt_param_in_data <= layer1_weight_rd_data;

        else
            -- Layer 1 biases (13..16)
            layer1_bias_re <= '1';
            layer1_out_idx := param_idx - (LAYER2_PARAMS + LAYER1_WEIGHTS);  -- Remove offset
            layer1_bias_rd_out_addr <= std_logic_vector(to_unsigned(layer1_out_idx, clog2(HIDDEN_SIZE)));
            opt_param_in_data <= layer1_bias_rd_data;
        end if;
    end process;

    -- ========================================================================
    -- OPTIMIZER UPDATE CONTROL
    -- ========================================================================
    -- Stream gradients to optimizer and apply weight updates

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                update_param_counter <= 0;
                weight_updates_done <= '0';
                opt_update_valid <= '0';

            elsif state = OPTIMIZER_UPDATE then
                if update_param_counter < TOTAL_PARAMS then
                    if opt_ready = '1' and opt_update_valid = '0' then
                        -- Optimizer is ready and we haven't sent this parameter yet
                        opt_gradient_data <= gradient_storage(update_param_counter);
                        opt_param_addr <= std_logic_vector(to_unsigned(update_param_counter, clog2(MAX_PARAMS_ADDR)));
                        -- opt_param_in_data is set by weight readback process (combinational)
                        opt_update_valid <= '1';
                    elsif opt_update_valid = '1' then
                        -- Clear valid after one cycle, wait for optimizer to process
                        opt_update_valid <= '0';
                        update_param_counter <= update_param_counter + 1;
                    end if;
                else
                    -- All parameters sent to optimizer
                    opt_update_valid <= '0';
                    weight_updates_done <= '1';
                end if;

            elsif state = IDLE then
                -- Reset for next iteration
                update_param_counter <= 0;
                weight_updates_done <= '0';
                opt_update_valid <= '0';
            end if;
        end if;
    end process;

    -- ========================================================================
    -- WEIGHT WRITE-BACK LOGIC
    -- ========================================================================
    -- Apply optimizer outputs to MLP weight memory
    -- NOTE: This requires decoding the parameter address to determine which layer/weight

    process(clk)
        variable param_num : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                layer1_weight_we_int <= '0';
                layer2_weight_we_int <= '0';
                layer1_bias_we_int <= '0';
                layer2_bias_we_int <= '0';

            elsif opt_param_out_valid = '1' then
                param_num := to_integer(unsigned(opt_param_out_addr));

                -- Determine which layer this parameter belongs to
                if param_num < LAYER2_PARAMS then
                    -- Layer 2 parameter
                    if param_num < LAYER2_WEIGHTS then
                        -- Layer 2 weight
                        layer2_weight_we_int <= '1';
                        layer2_weight_data_int <= opt_param_out_data;
                        -- Decode address: param_num = out_neuron × HIDDEN_SIZE + in_neuron
                        layer2_weight_out_addr_int <= std_logic_vector(to_unsigned(
                            param_num / HIDDEN_SIZE, 1));
                        layer2_weight_in_addr_int <= std_logic_vector(to_unsigned(
                            param_num mod HIDDEN_SIZE, clog2(HIDDEN_SIZE)));
                    else
                        -- Layer 2 bias
                        layer2_bias_we_int <= '1';
                        layer2_bias_data_int <= opt_param_out_data;
                        layer2_bias_out_addr_int <= (others => '0');  -- Only 1 output neuron
                        layer2_weight_we_int <= '0';
                    end if;
                else
                    -- Layer 1 parameter
                    param_num := param_num - LAYER2_PARAMS;
                    if param_num < LAYER1_WEIGHTS then
                        -- Layer 1 weight
                        layer1_weight_we_int <= '1';
                        layer1_weight_data_int <= opt_param_out_data;
                        -- Decode address: param_num = out_neuron × INPUT_SIZE + in_neuron
                        layer1_weight_out_addr_int <= std_logic_vector(to_unsigned(
                            param_num / INPUT_SIZE, clog2(HIDDEN_SIZE)));
                        layer1_weight_in_addr_int <= std_logic_vector(to_unsigned(
                            param_num mod INPUT_SIZE, clog2(INPUT_SIZE)));
                    else
                        -- Layer 1 bias
                        layer1_bias_we_int <= '1';
                        layer1_bias_data_int <= opt_param_out_data;
                        layer1_bias_out_addr_int <= std_logic_vector(to_unsigned(
                            param_num - LAYER1_WEIGHTS, clog2(HIDDEN_SIZE)));
                        layer1_weight_we_int <= '0';
                    end if;
                end if;
            else
                -- No write
                layer1_weight_we_int <= '0';
                layer2_weight_we_int <= '0';
                layer1_bias_we_int <= '0';
                layer2_bias_we_int <= '0';
            end if;
        end if;
    end process;

    -- ========================================================================
    -- DATA LATCHING
    -- ========================================================================

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                latched_input  <= (others => '0');
                latched_target <= (others => '0');
            elsif state = IDLE and train_valid = '1' then
                -- Latch training data
                latched_input  <= train_input;
                latched_target <= train_target;
            end if;
        end if;
    end process;

    -- ========================================================================
    -- SIGNAL ROUTING
    -- ========================================================================

    -- MLP input routing
    mlp_input_vector <= latched_input when state = FORWARD else
                        infer_input    when infer_valid = '1' else
                        (others => '0');

    -- Loss input routing
    loss_prediction <= mlp_output_vector;
    loss_target     <= latched_target;

    -- Backward pass routing
    mlp_grad_output_vector <= loss_grad_vector;

    -- Weight loading mux (external has priority over optimizer)
    layer1_weight_we_muxed       <= layer1_weight_we when layer1_weight_we = '1' else layer1_weight_we_int;
    layer1_weight_data_muxed     <= layer1_weight_data when layer1_weight_we = '1' else layer1_weight_data_int;
    layer1_weight_out_addr_muxed <= layer1_weight_out_addr when layer1_weight_we = '1' else layer1_weight_out_addr_int;
    layer1_weight_in_addr_muxed  <= layer1_weight_in_addr when layer1_weight_we = '1' else layer1_weight_in_addr_int;

    layer2_weight_we_muxed       <= layer2_weight_we when layer2_weight_we = '1' else layer2_weight_we_int;
    layer2_weight_data_muxed     <= layer2_weight_data when layer2_weight_we = '1' else layer2_weight_data_int;
    layer2_weight_out_addr_muxed <= layer2_weight_out_addr when layer2_weight_we = '1' else layer2_weight_out_addr_int;
    layer2_weight_in_addr_muxed  <= layer2_weight_in_addr when layer2_weight_we = '1' else layer2_weight_in_addr_int;

    -- Bias loading mux (external has priority over optimizer)
    layer1_bias_we_muxed       <= layer1_bias_we when layer1_bias_we = '1' else layer1_bias_we_int;
    layer1_bias_data_muxed     <= layer1_bias_data when layer1_bias_we = '1' else layer1_bias_data_int;
    layer1_bias_out_addr_muxed <= layer1_bias_out_addr when layer1_bias_we = '1' else layer1_bias_out_addr_int;

    layer2_bias_we_muxed       <= layer2_bias_we when layer2_bias_we = '1' else layer2_bias_we_int;
    layer2_bias_data_muxed     <= layer2_bias_data when layer2_bias_we = '1' else layer2_bias_data_int;
    layer2_bias_out_addr_muxed <= layer2_bias_out_addr when layer2_bias_we = '1' else layer2_bias_out_addr_int;

    -- Output routing
    train_loss       <= loss_value_int;
    train_loss_valid <= loss_valid_int;

    infer_output       <= mlp_output_vector;
    infer_output_valid <= mlp_output_valid when infer_valid = '1' else '0';
    infer_ready        <= mlp_input_ready when state = IDLE else '0';

    -- Debug
    debug_state <= "0000" when state = IDLE else
                   "0001" when state = FORWARD else
                   "0010" when state = LOSS_COMPUTE else
                   "0011" when state = BACKWARD else
                   "0100" when state = OPTIMIZER_UPDATE else
                   "0101" when state = TRAINING_DONE else
                   "1111";

end behavioral;
