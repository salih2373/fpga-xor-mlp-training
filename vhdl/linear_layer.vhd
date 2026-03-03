-- ============================================================================
-- LINEAR LAYER - Reusing Convolution Architecture
-- ============================================================================
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;  -- For clog2 function

entity linear_layer is
    generic(
        -- Layer dimensions
        INPUT_SIZE      : integer := 8;   -- Number of input neurons (input features)
        OUTPUT_SIZE     : integer := 4;   -- Number of output neurons

        -- Bit widths
        INPUT_WIDTH     : integer := 8;   -- Bit width of each input value
        WEIGHT_WIDTH    : integer := 8;   -- Bit width of each weight (kernel coefficient)
        OUTPUT_WIDTH    : integer := 16;  -- Bit width of output neurons
        ACCUM_WIDTH     : integer := 32;  -- Internal accumulator width

        -- Fixed-point configuration
        INPUT_FRAC_BITS  : integer := 4;  -- Fractional bits in input
        WEIGHT_FRAC_BITS : integer := 4;  -- Fractional bits in weights
        OUTPUT_FRAC_BITS : integer := 4;  -- Fractional bits in output (yes, you need this!)

        -- Backward pass configuration
        ENABLE_BACKWARD_G : boolean := true  -- Enable backward pass (set false for inference-only)
    );
    port(
        clk          : in  std_logic;
        rst          : in  std_logic;

        -- Forward pass interface
        input_vector : in  std_logic_vector(INPUT_SIZE * INPUT_WIDTH - 1 downto 0);
        input_valid  : in  std_logic;

        -- Weight loading interface (write)
        weight_we    : in  std_logic;  -- Weight write enable
        weight_data  : in  std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        weight_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE) - 1 downto 0);  -- Which output neuron
        weight_in_addr  : in std_logic_vector(clog2(INPUT_SIZE) - 1 downto 0);   -- Which input connection

        -- Weight reading interface (read)
        weight_re    : in  std_logic;  -- Weight read enable
        weight_rd_data  : out std_logic_vector(WEIGHT_WIDTH - 1 downto 0);  -- Read data output
        weight_rd_out_addr : in std_logic_vector(clog2(OUTPUT_SIZE) - 1 downto 0);  -- Which output neuron to read
        weight_rd_in_addr  : in std_logic_vector(clog2(INPUT_SIZE) - 1 downto 0);  -- Which input connection to read

        -- Bias loading interface (write)
        bias_we         : in  std_logic;
        bias_data       : in  std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        bias_out_addr   : in  std_logic_vector(clog2(OUTPUT_SIZE) - 1 downto 0);  -- Which output neuron

        -- Bias reading interface (read)
        bias_re         : in  std_logic;
        bias_rd_data    : out std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        bias_rd_out_addr: in  std_logic_vector(clog2(OUTPUT_SIZE) - 1 downto 0);

        -- Forward pass outputs
        output_vector: out std_logic_vector(OUTPUT_SIZE*OUTPUT_WIDTH-1 downto 0);
        output_valid : out std_logic;
        ready        : out std_logic;

        -- Backward pass interface (only active if ENABLE_BACKWARD_G = true)
        backward_trigger     : in  std_logic;  -- Start backward computation
        grad_output_vector   : in  std_logic_vector(OUTPUT_SIZE * OUTPUT_WIDTH - 1 downto 0);  -- ∂Loss/∂output
        grad_output_valid    : in  std_logic;

        -- Backward pass outputs
        grad_input_vector    : out std_logic_vector(INPUT_SIZE * OUTPUT_WIDTH - 1 downto 0);  -- ∂Loss/∂input
        grad_input_valid     : out std_logic;

        -- Weight and bias gradients (for optimizer)
        grad_weight_valid    : out std_logic;  -- Indicates weight gradient is ready
        grad_weight_data     : out std_logic_vector(OUTPUT_WIDTH - 1 downto 0);  -- One gradient at a time
        grad_weight_out_addr : out std_logic_vector(clog2(OUTPUT_SIZE) - 1 downto 0);  -- Which output neuron
        grad_weight_in_addr  : out std_logic_vector(clog2(INPUT_SIZE) - 1 downto 0);   -- Which input connection

        grad_bias_vector     : out std_logic_vector(OUTPUT_SIZE * OUTPUT_WIDTH - 1 downto 0);  -- ∂Loss/∂bias
        grad_bias_valid      : out std_logic;

        backward_ready       : out std_logic  -- Ready to accept new backward pass

    );
end linear_layer;

architecture behavioral of linear_layer is

     -- Arrays to hold extracted inputs and outputs
    type input_array_t is array (0 to INPUT_SIZE-1) of std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal inputs : input_array_t; -- extarcted inputs from input vector

    type output_array_t is array(0 to OUTPUT_SIZE-1)of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal outputs: output_array_t; -- extracted outputs to gove to ouptut vector


    -- Weight storage: weight[input_index][output_index]
    type weight_matrix_t is array (0 to INPUT_SIZE-1, 0 to OUTPUT_SIZE-1) of std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal weights : weight_matrix_t := (others => (others => (others => '0')));

    -- Bias storage: bias[output_index]
    type bias_array_t is array (0 to OUTPUT_SIZE-1) of std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal biases : bias_array_t := (others => (others => '0'));


    --MAC control signals
    type mac_clear_array_t is array(0 to OUTPUT_SIZE-1) of std_logic;
    type mac_valid_array_t is array(0 to OUTPUT_SIZE-1) of std_logic;
    signal mac_clears : mac_clear_array_t;
    signal mac_valids : mac_valid_array_t;
    signal mac_ready  : std_logic_vector(OUTPUT_SIZE-1 downto 0);

    -- Forward MAC input and output signals
    type mac_input_a_array_t is array(0 to OUTPUT_SIZE-1) of std_logic_vector(INPUT_WIDTH-1 downto 0);
    type mac_input_b_array_t is array(0 to OUTPUT_SIZE-1) of std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    type mac_output_array_t is array(0 to OUTPUT_SIZE-1) of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal mac_a_inputs : mac_input_a_array_t;
    signal mac_b_inputs : mac_input_b_array_t;
    signal mac_results : mac_output_array_t;  -- MAC results before adding bias

    -- computation tracking
    signal compute_counter : integer range 0 to INPUT_SIZE := 0;
    signal all_macs_ready   : std_logic;

    -- State machine (extended for backward pass)
    type state_t is (IDLE, COMPUTING, POST_ACCUM_WAIT, OUTPUT_READY,
                     BWD_GRAD_INPUT, BWD_GRAD_WEIGHT, BWD_DONE);
    signal state : state_t := IDLE;

    -- Internal ready signals
    signal internal_ready : std_logic;
    signal internal_backward_ready : std_logic;

    -- Backward pass signals
    type grad_output_array_t is array(0 to OUTPUT_SIZE-1) of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_outputs : grad_output_array_t;  -- Extracted grad_output values

    type grad_input_array_t is array(0 to INPUT_SIZE-1) of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_inputs : grad_input_array_t;  -- Computed grad_input values

    -- Storage for forward pass inputs (needed for weight gradients)
    signal saved_input : input_array_t;

    -- Backward pass MAC arrays (dedicated, INPUT_SIZE MACs for parallel grad_input computation)
    type bwd_mac_clear_array_t is array(0 to INPUT_SIZE-1) of std_logic;
    type bwd_mac_valid_array_t is array(0 to INPUT_SIZE-1) of std_logic;
    signal bwd_mac_clears : bwd_mac_clear_array_t;
    signal bwd_mac_valids : bwd_mac_valid_array_t;
    signal bwd_mac_ready  : std_logic_vector(INPUT_SIZE-1 downto 0);

    -- Backward MAC inputs (INPUT_SIZE MACs, each computes one grad_input[i])
    type bwd_mac_a_array_t is array(0 to INPUT_SIZE-1) of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    type bwd_mac_b_array_t is array(0 to INPUT_SIZE-1) of std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal bwd_mac_a_inputs : bwd_mac_a_array_t;
    signal bwd_mac_b_inputs : bwd_mac_b_array_t;

    signal all_bwd_macs_ready : std_logic;

    -- Backward pass iteration tracking
    signal bwd_output_counter : integer range 0 to OUTPUT_SIZE+2 := 0;

    -- Weight gradient computation (parallel multipliers)
    type grad_weight_matrix_t is array(0 to OUTPUT_SIZE-1, 0 to INPUT_SIZE-1) of std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_weights : grad_weight_matrix_t;  -- Computed weight gradients

    -- Weight gradient streaming state
    signal grad_weight_out_idx : integer range 0 to OUTPUT_SIZE := 0;
    signal grad_weight_in_idx  : integer range 0 to INPUT_SIZE := 0;

    -- Saturation constants for weight gradient computation
    constant MAX_GRAD_WEIGHT : signed(OUTPUT_WIDTH-1 downto 0) := '0' & (OUTPUT_WIDTH-2 downto 0 => '1');
    constant MIN_GRAD_WEIGHT : signed(OUTPUT_WIDTH-1 downto 0) := '1' & (OUTPUT_WIDTH-2 downto 0 => '0');

begin

    -- Input extraction is now done in the FSM process to latch values
    -- when input_valid='1', preventing corruption during COMPUTING state

    gen_output_concat: for i in 0 to OUTPUT_SIZE-1 generate
        output_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= outputs(i);
    end generate;

    -- Concatenate gradient arrays to output vectors (for backward pass)
    gen_grad_input_concat: for i in 0 to INPUT_SIZE-1 generate
        grad_input_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= grad_inputs(i);
    end generate;

    gen_grad_bias_concat: for i in 0 to OUTPUT_SIZE-1 generate
        grad_bias_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= grad_outputs(i);
    end generate;

    -- ============================================================================
    -- FORWARD PASS MACS (OUTPUT_SIZE parallel MACs)
    -- ============================================================================
    gen_forward_macs: for out_ch in 0 to OUTPUT_SIZE-1 generate

        fwd_mac_inst: entity work.quantized_mac
            generic map(
                INPUT_A_WIDTH      => INPUT_WIDTH,
                INPUT_B_WIDTH      => WEIGHT_WIDTH,
                ACCUM_WIDTH        => ACCUM_WIDTH,
                OUTPUT_WIDTH       => OUTPUT_WIDTH,
                INPUT_A_FRAC_BITS  => INPUT_FRAC_BITS,
                INPUT_B_FRAC_BITS  => WEIGHT_FRAC_BITS,
                OUTPUT_FRAC_BITS   => OUTPUT_FRAC_BITS
            )
            port map(
                clk        => clk,
                rst        => rst,
                clear_acc  => mac_clears(out_ch),
                operand_a  => mac_a_inputs(out_ch),
                operand_b  => mac_b_inputs(out_ch),
                valid_in   => mac_valids(out_ch),
                mac_result => mac_results(out_ch),  -- Output to mac_results instead of outputs
                overflow   => open,
                ready      => mac_ready(out_ch)
            );

    end generate;

    -- ============================================================================
    -- BACKWARD PASS MACS (INPUT_SIZE parallel MACs for grad_input)
    -- Only generated when ENABLE_BACKWARD_G = true (saves area for inference-only)
    -- ============================================================================
    gen_bwd_mac_guard: if ENABLE_BACKWARD_G generate
        gen_bwd_mac_units: for in_idx in 0 to INPUT_SIZE-1 generate

            bwd_mac_inst: entity work.quantized_mac
                generic map(
                    INPUT_A_WIDTH      => OUTPUT_WIDTH,  -- grad_output width
                    INPUT_B_WIDTH      => WEIGHT_WIDTH,
                    ACCUM_WIDTH        => ACCUM_WIDTH,
                    OUTPUT_WIDTH       => OUTPUT_WIDTH,
                    INPUT_A_FRAC_BITS  => OUTPUT_FRAC_BITS,
                    INPUT_B_FRAC_BITS  => WEIGHT_FRAC_BITS,
                    OUTPUT_FRAC_BITS   => OUTPUT_FRAC_BITS
                )
                port map(
                    clk        => clk,
                    rst        => rst,
                    clear_acc  => bwd_mac_clears(in_idx),
                    operand_a  => bwd_mac_a_inputs(in_idx),
                    operand_b  => bwd_mac_b_inputs(in_idx),
                    valid_in   => bwd_mac_valids(in_idx),
                    mac_result => grad_inputs(in_idx),
                    overflow   => open,
                    ready      => bwd_mac_ready(in_idx)
                );

        end generate;
    end generate;

    -- When backward is disabled, provide default values for undriven signals
    gen_no_bwd_mac: if not ENABLE_BACKWARD_G generate
        gen_bwd_defaults: for in_idx in 0 to INPUT_SIZE-1 generate
            grad_inputs(in_idx) <= (others => '0');
        end generate;
        bwd_mac_ready <= (others => '1');
    end generate;

    -- Connect MAC ready signals
    all_macs_ready <= '1' when mac_ready = (mac_ready'range => '1') else '0';
    all_bwd_macs_ready <= '1' when bwd_mac_ready = (bwd_mac_ready'range => '1') else '0';

    -- ============================================================================
    -- BIAS ADDITION (Combinational)
    -- ============================================================================
    -- Add bias to MAC results: output = MAC_result + bias
    gen_bias_addition: process(mac_results, biases)
        variable mac_result_signed : signed(OUTPUT_WIDTH-1 downto 0);
        variable bias_signed : signed(WEIGHT_WIDTH-1 downto 0);
        variable sum : signed(OUTPUT_WIDTH downto 0);  -- Extra bit for overflow detection
        variable max_val : signed(OUTPUT_WIDTH-1 downto 0);
        variable min_val : signed(OUTPUT_WIDTH-1 downto 0);
    begin
        max_val := to_signed(2**(OUTPUT_WIDTH-1) - 1, OUTPUT_WIDTH);
        min_val := to_signed(-2**(OUTPUT_WIDTH-1), OUTPUT_WIDTH);

        for i in 0 to OUTPUT_SIZE-1 loop
            mac_result_signed := signed(mac_results(i));
            bias_signed := signed(biases(i));

            -- Add with extra bit for overflow detection
            sum := resize(mac_result_signed, OUTPUT_WIDTH+1) + resize(bias_signed, OUTPUT_WIDTH+1);

            -- Saturate if overflow
            if sum > resize(max_val, OUTPUT_WIDTH+1) then
                outputs(i) <= std_logic_vector(max_val);
            elsif sum < resize(min_val, OUTPUT_WIDTH+1) then
                outputs(i) <= std_logic_vector(min_val);
            else
                outputs(i) <= std_logic_vector(resize(sum, OUTPUT_WIDTH));
            end if;
        end loop;
    end process;

    -- ============================================================================
    -- WEIGHT GRADIENT COMPUTATION (Parallel Multipliers)
    -- Only generated when ENABLE_BACKWARD_G = true (saves area for inference-only)
    -- ============================================================================
    gen_grad_weight_guard: if ENABLE_BACKWARD_G generate
        -- Compute: grad_weight[out_idx][in_idx] = grad_output[out_idx] × saved_input[in_idx]
        -- All OUTPUT_SIZE × INPUT_SIZE gradients computed in parallel (combinational)

        gen_weight_gradients: process(grad_outputs, saved_input)
            variable grad_out_signed : signed(OUTPUT_WIDTH-1 downto 0);
            variable saved_in_signed : signed(INPUT_WIDTH-1 downto 0);
            variable product : signed(OUTPUT_WIDTH + INPUT_WIDTH - 1 downto 0);
            variable product_scaled : signed(OUTPUT_WIDTH + INPUT_WIDTH - 1 downto 0);
            variable grad_weight_result : signed(OUTPUT_WIDTH-1 downto 0);
        begin
            for out_idx in 0 to OUTPUT_SIZE-1 loop
                for in_idx in 0 to INPUT_SIZE-1 loop
                    -- Extract signed values
                    grad_out_signed := signed(grad_outputs(out_idx));
                    saved_in_signed := signed(saved_input(in_idx));

                    -- Multiply: grad_output × input
                    product := grad_out_signed * saved_in_signed;

                    -- Scale: product has (OUTPUT_FRAC_BITS + INPUT_FRAC_BITS) fractional bits
                    -- We want OUTPUT_FRAC_BITS fractional bits in the result
                    -- So we need to shift right by INPUT_FRAC_BITS
                    product_scaled := shift_right(product, INPUT_FRAC_BITS);

                    -- Saturate to OUTPUT_WIDTH (using constants declared in architecture)
                    if product_scaled > resize(MAX_GRAD_WEIGHT, product_scaled'length) then
                        grad_weight_result := MAX_GRAD_WEIGHT;
                    elsif product_scaled < resize(MIN_GRAD_WEIGHT, product_scaled'length) then
                        grad_weight_result := MIN_GRAD_WEIGHT;
                    else
                        grad_weight_result := resize(product_scaled, OUTPUT_WIDTH);
                    end if;

                    grad_weights(out_idx, in_idx) <= std_logic_vector(grad_weight_result);
                end loop;
            end loop;
        end process;
    end generate;

    -- When backward is disabled, provide default values for undriven grad_weights
    gen_no_grad_weight: if not ENABLE_BACKWARD_G generate
        gen_grad_out_defaults: for out_idx in 0 to OUTPUT_SIZE-1 generate
            gen_grad_in_defaults: for in_idx in 0 to INPUT_SIZE-1 generate
                grad_weights(out_idx, in_idx) <= (others => '0');
            end generate;
        end generate;
    end generate;

    weight_storage: process(clk,rst)
        variable in_addr_int : integer;
        variable out_addr_int : integer;
    begin
        if rst = '1' then
            weights <= (others => (others => (others => '0')));
        elsif rising_edge(clk) then
         if weight_we = '1' then
                -- Convert addresses to integers
                in_addr_int  := to_integer(unsigned(weight_in_addr));
                out_addr_int := to_integer(unsigned(weight_out_addr));

                -- Bounds checking
                if in_addr_int < INPUT_SIZE and out_addr_int < OUTPUT_SIZE then
                    weights(in_addr_int, out_addr_int) <= weight_data;
                end if;
            end if;
        end if;
    end process;

    -- Weight read process (combinational for immediate access)
    weight_read: process(weight_re, weight_rd_in_addr, weight_rd_out_addr, weights)
        variable rd_in_addr_int : integer;
        variable rd_out_addr_int : integer;
    begin
        weight_rd_data <= (others => '0');  -- Default

        if weight_re = '1' then
            -- Convert addresses to integers
            rd_in_addr_int  := to_integer(unsigned(weight_rd_in_addr));
            rd_out_addr_int := to_integer(unsigned(weight_rd_out_addr));

            -- Bounds checking and read
            if rd_in_addr_int < INPUT_SIZE and rd_out_addr_int < OUTPUT_SIZE then
                weight_rd_data <= weights(rd_in_addr_int, rd_out_addr_int);
            end if;
        end if;
    end process;

    -- Bias write process
    bias_storage: process(clk, rst)
        variable out_addr_int : integer;
    begin
        if rst = '1' then
            biases <= (others => (others => '0'));
        elsif rising_edge(clk) then
            if bias_we = '1' then
                out_addr_int := to_integer(unsigned(bias_out_addr));
                if out_addr_int < OUTPUT_SIZE then
                    biases(out_addr_int) <= bias_data;
                end if;
            end if;
        end if;
    end process;

    -- Bias read process (combinational for immediate access)
    bias_read: process(bias_re, bias_rd_out_addr, biases)
        variable rd_out_addr_int : integer;
    begin
        bias_rd_data <= (others => '0');  -- Default

        if bias_re = '1' then
            rd_out_addr_int := to_integer(unsigned(bias_rd_out_addr));
            if rd_out_addr_int < OUTPUT_SIZE then
                bias_rd_data <= biases(rd_out_addr_int);
            end if;
        end if;
    end process;

    control_fsm:process(clk,rst)
    begin
        if rst = '1' then
            state <= IDLE;
            compute_counter <= 0;
            bwd_output_counter <= 0;
            grad_weight_out_idx <= 0;
            grad_weight_in_idx <= 0;
            output_valid <= '0';
            grad_input_valid <= '0';
            grad_weight_valid <= '0';
            grad_bias_valid <= '0';
            mac_clears <= (others => '0');
            mac_valids <= (others => '0');
            bwd_mac_clears <= (others => '0');
            bwd_mac_valids <= (others => '0');
            internal_ready <= '1';
            internal_backward_ready <= '0';
            grad_outputs <= (others => (others => '0'));
            -- grad_inputs is driven by backward MAC outputs, don't initialize here

        elsif rising_edge(clk) then

            -- Default: clear all control signals
            -- These can be overridden by state-specific logic below
            mac_clears <= (others => '0');
            mac_valids <= (others => '0');
            grad_weight_valid <= '0';  -- Pulse signal

            -- Don't default bwd_mac signals to 0 - let states control them explicitly
            -- to avoid timing issues with clear/valid signals

            case state is

                when IDLE =>
                    output_valid <= '0';
                    internal_ready <= '1';  -- Ready to accept new data
                    internal_backward_ready <= '0';
                    compute_counter <= 0;
                    bwd_mac_valids <= (others => '0');
                    bwd_mac_clears <= (others => '0');

                    if input_valid = '1' then
                        -- Latch inputs from input_vector when valid
                        for i in 0 to INPUT_SIZE-1 loop
                            inputs(i) <= input_vector((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
                        end loop;

                        -- Save inputs for backward pass (if enabled)
                        if ENABLE_BACKWARD_G then
                            for i in 0 to INPUT_SIZE-1 loop
                                saved_input(i) <= input_vector((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
                            end loop;
                        end if;

                        state <= COMPUTING;
                        internal_ready <= '0';  -- Lower ready immediately after accepting data
                        compute_counter <= 0;
                        mac_clears <=(others => '1');
                    end if;

                when COMPUTING =>
                    internal_ready <= '0';
                    bwd_mac_valids <= (others => '0');
                    bwd_mac_clears <= (others => '0');

                    if compute_counter < INPUT_SIZE then
                        -- Feed current input and corresponding weights to all MACs
                        for out_ch in 0 to OUTPUT_SIZE-1 loop
                            mac_a_inputs(out_ch) <= inputs(compute_counter);
                            mac_b_inputs(out_ch) <= weights(compute_counter, out_ch);
                        end loop;

                        compute_counter <= compute_counter + 1;
                        mac_valids <= (others => '1'); -- trigger all macs

                    else
                        -- Finished feeding all inputs; allow MAC pipeline one cycle to flush
                        mac_valids <= (others => '0');
                        state <= POST_ACCUM_WAIT;
                        output_valid <= '0';
                        internal_ready <= '0';
                        internal_backward_ready <= '0';
                    end if;

                when POST_ACCUM_WAIT =>
                    -- Wait a cycle so quantized MACs can present the final accumulated result
                    mac_valids <= (others => '0');
                    mac_clears <= (others => '0');
                    bwd_mac_valids <= (others => '0');
                    bwd_mac_clears <= (others => '0');
                    internal_ready <= '0';
                    internal_backward_ready <= '0';
                    output_valid <= '0';
                    state <= OUTPUT_READY;

                when OUTPUT_READY =>
                    output_valid <= '1';

                    -- Don't assert ready immediately - wait for current output to be consumed first
                    -- This prevents same-cycle handshake corruption with elastic buffer
                    if input_valid = '0' then
                        internal_ready <= '1';  -- Ready only when no valid input present
                    else
                        internal_ready <= '0';  -- Lower ready when accepting new data
                    end if;

                    -- Set backward_ready when backward pass is enabled
                    if ENABLE_BACKWARD_G then
                        internal_backward_ready <= '1';
                    else
                        internal_backward_ready <= '0';
                    end if;

                    -- Priority: new forward pass
                    if input_valid = '1' then
                        -- Latch new inputs from input_vector when valid
                        for i in 0 to INPUT_SIZE-1 loop
                            inputs(i) <= input_vector((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
                        end loop;

                        -- Save inputs for backward pass (if enabled)
                        if ENABLE_BACKWARD_G then
                            for i in 0 to INPUT_SIZE-1 loop
                                saved_input(i) <= input_vector((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
                            end loop;
                        end if;

                        state <= COMPUTING;
                        internal_ready <= '0';
                        internal_backward_ready <= '0';
                        compute_counter <= 0;
                        mac_clears <= (others => '1');
                        output_valid <= '0';

                    -- Second priority: backward pass trigger
                    elsif backward_trigger = '1' and grad_output_valid = '1' then
                        -- Start backward pass
                        -- Latch grad_output from grad_output_vector
                        for i in 0 to OUTPUT_SIZE-1 loop
                            grad_outputs(i) <= grad_output_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH);
                        end loop;

                        state <= BWD_GRAD_INPUT;
                        internal_ready <= '0';
                        internal_backward_ready <= '0';
                        output_valid <= '0';
                        bwd_output_counter <= 0;
                        -- Don't pre-clear here, let BWD_GRAD_INPUT handle it

                    elsif not ENABLE_BACKWARD_G then
                        -- Backward disabled: stay in OUTPUT_READY this cycle
                        -- (output_valid='1' is asserted at top of this state)
                        -- then the NEXT cycle, if no new input, we'll go to IDLE
                        -- via the else branch below. This ensures output_valid
                        -- is high for at least 1 cycle.
                        state <= IDLE;
                    else
                        -- ENABLE_BACKWARD_G=true, no triggers → STAY in OUTPUT_READY
                        -- This keeps backward_ready high and output_valid high
                        state <= OUTPUT_READY;
                    end if;

                -- ============================================================
                -- BACKWARD PASS STATES (Simplified with dedicated parallel MACs)
                -- ============================================================

                when BWD_GRAD_INPUT =>
                    -- Compute grad_input[i] = Σ(grad_output[j] × W[j][i]) for all i in parallel
                    -- We have INPUT_SIZE dedicated backward MACs, each computing one grad_input[i]
                    -- Iterate OUTPUT_SIZE+1 times: first cycle clears, next OUTPUT_SIZE cycles accumulate

                    internal_ready <= '0';
                    internal_backward_ready <= '0';
                    grad_input_valid <= '0';
                    grad_bias_valid <= '0';

                    if bwd_output_counter = 0 then
                        -- First cycle (counter=0): Clear MACs
                        bwd_mac_clears <= (others => '1');
                        bwd_mac_valids <= (others => '0');
                        bwd_output_counter <= bwd_output_counter + 1;

                    elsif bwd_output_counter <= OUTPUT_SIZE then
                        -- Cycles 1-4 (counter=1,2,3,4): Release clears and feed data[0,1,2,3]
                        bwd_mac_clears <= (others => '0');

                        -- Feed grad_output[counter-1] and weights to all backward MACs
                        for in_idx in 0 to INPUT_SIZE-1 loop
                            bwd_mac_a_inputs(in_idx) <= grad_outputs(bwd_output_counter - 1);  -- grad_output[j]
                            bwd_mac_b_inputs(in_idx) <= weights(in_idx, bwd_output_counter - 1);  -- W[j][i]
                        end loop;

                        bwd_output_counter <= bwd_output_counter + 1;
                        bwd_mac_valids <= (others => '1');  -- Trigger all backward MACs

                    elsif bwd_output_counter = OUTPUT_SIZE + 1 then
                        -- Cycle 5 (counter=5): Wait one cycle for last MAC operation to complete
                        bwd_mac_clears <= (others => '0');
                        bwd_mac_valids <= (others => '0');
                        bwd_output_counter <= bwd_output_counter + 1;

                    else
                        -- Cycle 6+ (counter>5): MACs should be done, check ready
                        bwd_mac_clears <= (others => '0');
                        bwd_mac_valids <= (others => '0');

                        if all_bwd_macs_ready = '1' then
                            -- grad_inputs are now ready (directly from backward MAC outputs)
                            grad_input_valid <= '1';
                            grad_bias_valid <= '1';  -- grad_bias = grad_output (passthrough)

                            -- Transition to weight gradient streaming state
                            grad_weight_out_idx <= 0;
                            grad_weight_in_idx <= 0;
                            state <= BWD_GRAD_WEIGHT;
                        end if;
                    end if;

                when BWD_GRAD_WEIGHT =>
                    -- Stream out weight gradients one per cycle
                    -- grad_weights[out_idx][in_idx] are already computed (combinational)
                    -- Just need to output them sequentially

                    internal_ready <= '0';
                    internal_backward_ready <= '0';
                    grad_input_valid <= '1';  -- Keep grad_input valid
                    grad_bias_valid <= '1';   -- Keep grad_bias valid
                    bwd_mac_valids <= (others => '0');
                    bwd_mac_clears <= (others => '0');

                    -- Output current weight gradient
                    grad_weight_valid <= '1';
                    grad_weight_data <= grad_weights(grad_weight_out_idx, grad_weight_in_idx);
                    grad_weight_out_addr <= std_logic_vector(to_unsigned(grad_weight_out_idx, clog2(OUTPUT_SIZE)));
                    grad_weight_in_addr <= std_logic_vector(to_unsigned(grad_weight_in_idx, clog2(INPUT_SIZE)));

                    -- Increment indices (iterate over all OUTPUT_SIZE × INPUT_SIZE gradients)
                    if grad_weight_in_idx < INPUT_SIZE - 1 then
                        grad_weight_in_idx <= grad_weight_in_idx + 1;
                    else
                        grad_weight_in_idx <= 0;
                        if grad_weight_out_idx < OUTPUT_SIZE - 1 then
                            grad_weight_out_idx <= grad_weight_out_idx + 1;
                        else
                            -- All gradients streamed, transition to BWD_DONE
                            state <= BWD_DONE;
                        end if;
                    end if;

                when BWD_DONE =>
                    -- Backward pass complete
                    grad_input_valid <= '1';
                    grad_bias_valid <= '1';
                    grad_weight_valid <= '0';  -- Stop streaming
                    internal_backward_ready <= '1';
                    bwd_mac_valids <= (others => '0');
                    bwd_mac_clears <= (others => '0');

                    -- Return to IDLE on next cycle
                    state <= IDLE;
                    grad_input_valid <= '0';
                    grad_bias_valid <= '0';

            end case;
        end if;
    end process;

    -- Connect internal ready signals to outputs
    ready <= internal_ready;
    backward_ready <= internal_backward_ready;

end architecture;
