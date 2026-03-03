--Full Multi-Channel Convolution:  with seperated kernel addressing and quantized mac
-- Key insight: Each output channel gets its own MAC unit for parallelization
-- Without time multiplexing

-- Counter Package
library ieee;
USE ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

package counter_pkg is
  function clog2(n : positive) return positive;
end package;

package body counter_pkg is
    function clog2(n : positive) return positive is
    begin
        -- Handle edge case: clog2(1) should return 1 (need at least 1 bit for address)
        -- log2(1) = 0, but we need minimum 1 bit to represent an address
        if n = 1 then
            return 1;
        else
            return positive(ceil(log2(real(n))));
        end if;
    end function;
end package body;

-- Counter Entity
library ieee;
USE ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;
use work.counter_pkg.all;

entity counter is
    generic (
        MAX_VALUE : natural
    );
    port (
        clk : in std_logic;
        rst : in std_logic;
        enable : in std_logic := '0';
        d_out : out std_logic_vector(clog2(MAX_VALUE+1) - 1 downto 0) := (others => '0')
    );
end entity;

architecture rtl of counter is
    signal count_r : unsigned(d_out'range) := to_unsigned(0, d_out'length);
begin
    d_out <= std_logic_vector(count_r);
    process (clk, rst) is
    begin
        if (rst = '1') then
            count_r <= to_unsigned(0, count_r'length);
        elsif (rising_edge(clk)) then
            if (enable = '1') then
                if (count_r = MAX_VALUE) then
                    count_r <= to_unsigned(0, count_r'length);
                else
                    count_r <= count_r + 1;
                end if;
            end if;
        end if;
    end process;
end architecture;

-- Shift Register Entity
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;

entity shift_register is
    generic (
        DATA_WIDTH: positive;
        NUM_POINTS: positive
    );
    port (
        clk : in std_logic;
        d_in : in std_logic_vector(DATA_WIDTH - 1 downto 0);
        d_out : out std_logic_vector(DATA_WIDTH*NUM_POINTS - 1 downto 0);
        valid_in : in std_logic;
        rst : in std_logic;
        valid_out : out std_logic := '0'
    );
end entity;

architecture rtl of shift_register is
  signal q_i : std_logic_vector(d_out'range) := (others => '0');
  signal counter_enable : std_logic := '0';
  signal counter : std_logic_vector(clog2(NUM_POINTS + 1) - 1 downto 0) := (others => '0');
begin
    counter_i : entity work.counter
      generic map (
        MAX_VALUE => NUM_POINTS
      )
      port map (
        rst => rst,
        enable => counter_enable,
        d_out => counter,
        clk => clk
    );
  counter_enable <= '1' when valid_in = '1' and unsigned(counter) < NUM_POINTS
                    else '0';
  valid_out <= '1' when unsigned(counter) = NUM_POINTS
               else '0';
  d_out <= q_i;
  process(clk, rst)
  begin
    if rst = '1' then
        q_i <= (others => '0');
    elsif rising_edge(clk) then
        if valid_in = '1' then
            q_i <= q_i(DATA_WIDTH*(NUM_POINTS-1) - 1 downto 0) & d_in;
        end if;
    end if;
  end process;
end architecture;



 -- quantized_mac.vhd
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity quantized_mac is
    generic(
        INPUT_A_WIDTH      : integer := 4;
        INPUT_B_WIDTH      : integer := 4;
        ACCUM_WIDTH        : integer := 16;
        OUTPUT_WIDTH       : integer := 8;
        INPUT_A_FRAC_BITS  : integer := 2;
        INPUT_B_FRAC_BITS  : integer := 2;
        OUTPUT_FRAC_BITS   : integer := 4
    );
    port(
        clk        : in  std_logic;
        rst        : in  std_logic;
        clear_acc  : in  std_logic;
        operand_a  : in  std_logic_vector(INPUT_A_WIDTH - 1 downto 0);
        operand_b  : in  std_logic_vector(INPUT_B_WIDTH - 1 downto 0);
        valid_in   : in  std_logic;
        mac_result : out std_logic_vector(OUTPUT_WIDTH - 1 downto 0);
        overflow   : out std_logic;
        ready      : out std_logic
    );
end quantized_mac;

architecture behavioral of quantized_mac is

    constant PRODUCT_FRAC_BITS : integer := INPUT_A_FRAC_BITS + INPUT_B_FRAC_BITS;
    constant SHIFT_AMOUNT : integer := PRODUCT_FRAC_BITS - OUTPUT_FRAC_BITS;

    signal accumulator : signed(ACCUM_WIDTH - 1 downto 0) := (others => '0');
    signal quantized_result : signed(OUTPUT_WIDTH - 1 downto 0);

    -- Saturation limits for signed fixed-point output
    -- For a signed number of N bits: max = 2^(N-1) - 1, min = -2^(N-1)
    -- Use bit patterns to avoid integer overflow in GHDL
    constant MAX_OUTPUT : signed(OUTPUT_WIDTH - 1 downto 0) :=
        '0' & (OUTPUT_WIDTH-2 downto 0 => '1');  -- 0111...1111
    constant MIN_OUTPUT : signed(OUTPUT_WIDTH - 1 downto 0) :=
        '1' & (OUTPUT_WIDTH-2 downto 0 => '0');  -- 1000...0000

begin


    process(clk, rst)
        variable product : signed(INPUT_A_WIDTH + INPUT_B_WIDTH - 1 downto 0);
        variable shifted_accum : signed(ACCUM_WIDTH - 1 downto 0);
        variable rounded_result : signed(ACCUM_WIDTH - 1 downto 0);
        variable round_bit : std_logic;
    begin
        if rst = '1' then
            accumulator <= (others => '0');
            quantized_result <= (others => '0');
            overflow <= '0';

        elsif rising_edge(clk) then
            overflow <= '0';

            -- MAC operation
            if clear_acc = '1' then
                accumulator <= (others => '0');
            elsif valid_in = '1' then
                product := signed(operand_a) * signed(operand_b);
                accumulator <= accumulator + resize(product, ACCUM_WIDTH);
            end if;

            -- Quantization logic
            if SHIFT_AMOUNT > 0 then
                -- Need to reduce fractional bits
                shifted_accum := shift_right(accumulator, SHIFT_AMOUNT);

                -- Round-half-to-even implementation
                round_bit := accumulator(SHIFT_AMOUNT - 1);

                if round_bit = '0' then
                    -- Less than half: round down
                    rounded_result := shifted_accum;

                elsif SHIFT_AMOUNT > 1 and accumulator(SHIFT_AMOUNT - 2 downto 0) = (SHIFT_AMOUNT - 2 downto 0 => '0') then
                    -- Exactly half: round to even
                    if shifted_accum(0) = '1' then
                        rounded_result := shifted_accum + 1;  -- Round up to even
                    else
                        rounded_result := shifted_accum;      -- Keep even
                    end if;

                else
                    -- More than half: round up
                    rounded_result := shifted_accum + 1;
                end if;

            elsif SHIFT_AMOUNT < 0 then
                -- Need to increase fractional bits
                rounded_result := shift_left(accumulator, abs(SHIFT_AMOUNT));

            else
                -- Fractional bits already aligned
                rounded_result := accumulator;
            end if;

            -- Saturation
            if rounded_result > resize(MAX_OUTPUT, ACCUM_WIDTH) then
                quantized_result <= MAX_OUTPUT;
                overflow <= '1';
            elsif rounded_result < resize(MIN_OUTPUT, ACCUM_WIDTH) then
                quantized_result <= MIN_OUTPUT;
                overflow <= '1';
            else
                quantized_result <= rounded_result(OUTPUT_WIDTH - 1 downto 0);
            end if;

        end if;
    end process;

    mac_result <= std_logic_vector(quantized_result);
    ready <= '1';

end behavioral;



library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;
use work.counter_pkg.all;

entity conv1d_multichannel is
    generic(
        -- Data width parameters
        INPUT_WIDTH     : integer := 6;
        KERNEL_WIDTH    : integer := 4;  -- Separate kernel width as Leo suggested
        OUTPUT_WIDTH    : integer := 8;
        ACCUM_WIDTH     : integer := 16;

        -- Fixed-point precision control
        INPUT_A_FRAC_BITS : integer := 2;  -- Fractional bits in input data
        INPUT_B_FRAC_BITS : integer := 2;  -- Fractional bits in kernel coefficients
        OUTPUT_FRAC_BITS  : integer := 4;  -- Fractional bits in output

        -- Convolution parameters
        KERNEL_SIZE     : integer := 3;
        INPUT_CHANNELS  : integer := 2;
        OUTPUT_CHANNELS : integer := 2;
        INPUT_SAMPLES   : integer := 6;-- why we need this ))))))

        -- Address width generics for scalability (as Leo requested)
        INPUT_CH_ADDR_WIDTH  : integer := 2;
        OUTPUT_CH_ADDR_WIDTH : integer := 2;
        KERNEL_POS_ADDR_WIDTH: integer := 2;

        -- DEbug toggle
        DEBUG_G : boolean := false
    );

    port(
        clk          : in  std_logic;
        rst          : in  std_logic;

        -- Input data
        data_in      : in  std_logic_vector(INPUT_CHANNELS*INPUT_WIDTH-1 downto 0);
        valid_in     : in  std_logic;

        -- Improved kernel addressing (separate lines as Leo requested)
        kernel_coeff    : in  std_logic_vector(KERNEL_WIDTH-1 downto 0);
        kernel_we       : in  std_logic;
        output_ch_addr  : in  std_logic_vector(OUTPUT_CH_ADDR_WIDTH-1 downto 0);
        input_ch_addr   : in  std_logic_vector(INPUT_CH_ADDR_WIDTH-1 downto 0);
        kernel_pos_addr : in  std_logic_vector(KERNEL_POS_ADDR_WIDTH-1 downto 0);

        -- Output
        conv_out     : out std_logic_vector(OUTPUT_CHANNELS*OUTPUT_WIDTH-1 downto 0);
        valid_out    : out std_logic;
        ready_out    : out std_logic
    );
end conv1d_multichannel;

architecture behavioral of conv1d_multichannel is


    -- Input channel extraction type and signal
    type input_data_array_t is array(0 to INPUT_CHANNELS-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal input_data : input_data_array_t;

    -- Shift register types and signals
    type shift_reg_array_t is array(0 to INPUT_CHANNELS-1) of
        std_logic_vector(KERNEL_SIZE*INPUT_WIDTH-1 downto 0);
    signal shift_reg_outputs : shift_reg_array_t;
    signal shift_reg_valids : std_logic_vector(INPUT_CHANNELS-1 downto 0);
    signal shift_reg_enable : std_logic;
    signal all_shift_regs_valid : std_logic;

    -- Window data extraction type and signal
    type window_2d_array_t is array(0 to INPUT_CHANNELS-1, 0 to KERNEL_SIZE-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal window_data : window_2d_array_t;

    --Hold in LOAD_WINDOW one extra cycle after all_shift_regs_valid first goes high. That guarantees the last valid sample is captured before you transition.
    signal window_full    : std_logic;
    signal window_full_d1 : std_logic := '0';


    -- Kernel storage type and signal
    type kernel_3d_array_t is array(0 to OUTPUT_CHANNELS-1, 0 to INPUT_CHANNELS-1, 0 to KERNEL_SIZE-1) of
        std_logic_vector(KERNEL_WIDTH-1 downto 0);
    signal kernel_coeffs : kernel_3d_array_t := (others => (others => (others => (others => '0'))));

    -- MAC related types
    type mac_result_array_t is array(0 to OUTPUT_CHANNELS-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    type mac_input_array_t is array(0 to OUTPUT_CHANNELS-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    type mac_kernel_array_t is array(0 to OUTPUT_CHANNELS-1) of
        std_logic_vector(KERNEL_WIDTH-1 downto 0);

    -- MAC signals
    signal mac_results : mac_result_array_t;
    signal mac_clears : std_logic_vector(OUTPUT_CHANNELS-1 downto 0);
    signal mac_valids : std_logic_vector(OUTPUT_CHANNELS-1 downto 0);
    signal mac_a_inputs : mac_input_array_t;
    signal mac_b_inputs : mac_kernel_array_t;

    -- Control state machine
    type state_t is (IDLE, LOAD_WINDOW, PROCESSING, LATCH_RESULT, OUTPUT_READY);
    signal state : state_t := IDLE;
    signal input_ch_index : integer range 0 to INPUT_CHANNELS := 0;
    signal kernel_index : integer range 0 to KERNEL_SIZE := 0;
    signal wait_cycles : integer := 0;

    -- Result latching
    signal latched_results : mac_result_array_t := (others => (others => '0'));
    signal result_valid : std_logic := '0';

begin

    -- Extract input channels from concatenated input
    gen_input_extract: for i in 0 to INPUT_CHANNELS-1 generate
        input_data(i) <= data_in((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
    end generate;

    -- Generate shift registers for each input channel
    gen_shift_regs: for i in 0 to INPUT_CHANNELS-1 generate
        shift_reg_inst: entity work.shift_register
            generic map(
                DATA_WIDTH => INPUT_WIDTH,
                NUM_POINTS => KERNEL_SIZE
            )
            port map(
                clk       => clk,
                rst       => rst,
                d_in      => input_data(i),
                d_out     => shift_reg_outputs(i),
                valid_in  => shift_reg_enable,
                valid_out => shift_reg_valids(i)
            );
    end generate;

-- Contract: window_data(ch, 0) = oldest ... window_data(ch, KERNEL_SIZE-1) = newest
    gen_window_extract: for ch in 0 to INPUT_CHANNELS-1 generate
      gen_window_positions: for pos in 0 to KERNEL_SIZE-1 generate
        window_data(ch, pos) <= shift_reg_outputs(ch)((KERNEL_SIZE - pos) * INPUT_WIDTH - 1 downto (KERNEL_SIZE - pos - 1) * INPUT_WIDTH);
      end generate;
    end generate;

---- Debug block (only active if DEBUG_G = true)
gen_debug : if DEBUG_G generate
    -- Raw shift register output for CH0
    signal dbg_sr_ch0          : std_logic_vector(KERNEL_SIZE*INPUT_WIDTH-1 downto 0);
    signal dbg_window_ch0_flat : std_logic_vector(KERNEL_SIZE*INPUT_WIDTH-1 downto 0); -- Flattened window for CH0: [pos0(oldest), pos1, pos2(newest)] contiguous
    signal debug_window_0 : std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal debug_window_1 : std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal debug_window_2 : std_logic_vector(INPUT_WIDTH-1 downto 0);
begin

    dbg_sr_ch0 <= shift_reg_outputs(0);

    gen_dbg_flat: for pos in 0 to KERNEL_SIZE-1 generate -- All shift registers valid check
        dbg_window_ch0_flat((pos+1)*INPUT_WIDTH-1 downto pos*INPUT_WIDTH) <= window_data(0, pos);
    end generate;

    debug_window_0 <= window_data(0, 0);
    debug_window_1 <= window_data(0, 1);
    debug_window_2 <= window_data(0, 2);

end generate;


-- replace old all_sift_regs_valid wire with:
window_full <= '1' when shift_reg_valids = (shift_reg_valids'range => '1') else '0';



    -- Generate quantized MAC units for each output channel
    gen_mac_units: for out_ch in 0 to OUTPUT_CHANNELS-1 generate
        mac_inst: entity work.quantized_mac
            generic map(
                INPUT_A_WIDTH => INPUT_WIDTH,
                INPUT_B_WIDTH => KERNEL_WIDTH,
                ACCUM_WIDTH   => ACCUM_WIDTH,
                OUTPUT_WIDTH  => OUTPUT_WIDTH,
                INPUT_A_FRAC_BITS => INPUT_A_FRAC_BITS,
                INPUT_B_FRAC_BITS => INPUT_B_FRAC_BITS,
                OUTPUT_FRAC_BITS  => OUTPUT_FRAC_BITS
            )
            port map(
                clk        => clk,
                rst        => rst,
                clear_acc  => mac_clears(out_ch),
                operand_a  => mac_a_inputs(out_ch),
                operand_b  => mac_b_inputs(out_ch),
                valid_in   => mac_valids(out_ch),
                mac_result => mac_results(out_ch),
                overflow   => open,  -- Not using overflow for now
                ready      => open   -- Not using ready for now
            );
    end generate;

    -- Improved kernel coefficient storage with separate addressing
    kernel_storage_process: process(clk, rst)
        variable out_ch_int : integer;
        variable in_ch_int : integer;
        variable kernel_pos_int : integer;
    begin
        if rst = '1' then
            kernel_coeffs <= (others => (others => (others => (others => '0'))));
        elsif rising_edge(clk) then
            if kernel_we = '1' then
                -- Convert addresses to integers with bounds checking
                if unsigned(output_ch_addr) < OUTPUT_CHANNELS and
                   unsigned(input_ch_addr) < INPUT_CHANNELS and
                   unsigned(kernel_pos_addr) < KERNEL_SIZE then

                    out_ch_int := to_integer(unsigned(output_ch_addr));
                    in_ch_int := to_integer(unsigned(input_ch_addr));
                    kernel_pos_int := to_integer(unsigned(kernel_pos_addr));

                    kernel_coeffs(out_ch_int, in_ch_int, kernel_pos_int) <= kernel_coeff;
                end if;
            end if;
        end if;
    end process;

    -- Main control state machine (keeping original structure)
    control_process: process(clk, rst)
    begin
        if rst = '1' then
            state <= IDLE;
            input_ch_index <= 0;
            kernel_index <= 0;
            wait_cycles <= 0;

            mac_clears <= (others => '0');
            mac_valids <= (others => '0');
            latched_results <= (others => (others => '0'));
            result_valid <= '0';

        elsif rising_edge(clk) then
            -- Default assignments
            mac_valids <= (others => '0');
            -- register it (in your control_process, at the top of the rising_edge(clk) branch)
            window_full_d1 <= window_full;

            case state is

                when IDLE =>
                    --remove all lines in control_process that assign shift_reg_enable (both in IDLE and LOAD_WINDOW). This guarantees your very first valid_in='1' will actually shift data.
                    input_ch_index <= 0;
                    kernel_index <= 0;
                    wait_cycles <= 0;
                    mac_clears <= (others => '0');
                    result_valid <= '0';

                    if valid_in = '1' then
                        state <= LOAD_WINDOW;

                    end if;

                when LOAD_WINDOW =>


                    -- WAIT ONE EXTRA CYCLE after we first see the window full
                    -- i.e., require it to be full on TWO consecutive cycles
                    if window_full = '1' and window_full_d1 = '1' then
                        state <= PROCESSING;
                        input_ch_index <= 0;
                        kernel_index   <= 0;
                        mac_clears     <= (others => '1');  -- clear accumulators

                    end if;

                when PROCESSING =>
                    mac_clears <= (others => '0');

                    -- Process all input channels and kernel positions
                    if input_ch_index < INPUT_CHANNELS then
                        if kernel_index < KERNEL_SIZE then
                            -- Send data to ALL output MAC units simultaneously (parallel processing)
                            for out_ch in 0 to OUTPUT_CHANNELS-1 loop
                                mac_a_inputs(out_ch) <= window_data(input_ch_index, kernel_index);
                                mac_b_inputs(out_ch) <= kernel_coeffs(out_ch, input_ch_index, kernel_index);
                            end loop;
                            mac_valids <= (others => '1');

                            kernel_index <= kernel_index + 1;
                        else
                            -- Move to next input channel
                            kernel_index <= 0;
                            input_ch_index <= input_ch_index + 1;
                        end if;
                    else
                        -- All processing complete
                        state <= LATCH_RESULT;
                        wait_cycles <= 0;
                    end if;
                when LATCH_RESULT =>
                    -- Wait for MACs to finish (pipeline delay), then latch result
                    wait_cycles <= wait_cycles + 1;
                    if wait_cycles >= 2 then  -- Adjust based on MAC pipeline depth
                        latched_results <= mac_results;  -- Latch ALL output channels
                        state <= OUTPUT_READY;
                        result_valid <= '1';
                        wait_cycles <= 0;
                    end if;

                when OUTPUT_READY =>
                    -- OPTIMIZED: Single-cycle valid (immediate transition)
                    -- Proven to work correctly in multiplexed version (2025-11-02)
                    result_valid <= '0';
                    wait_cycles <= 0;
                    if valid_in = '1' then
                        state <= LOAD_WINDOW;
                    else
                        state <= IDLE;
                    end if;

            end case;
        end if;
    end process;

-- Replace any sequential assignments to shift_reg_enable in the FSM
-- with this single concurrent assignment at architecture scope:
    shift_reg_enable <= valid_in when (state = IDLE or state = LOAD_WINDOW) else '0';

    -- Output concatenation
    gen_output_concat: for i in 0 to OUTPUT_CHANNELS-1 generate
        conv_out((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= latched_results(i);
    end generate;

    valid_out <= result_valid;
    ready_out <= '1' when state = IDLE or state = LOAD_WINDOW else '0';

end behavioral;