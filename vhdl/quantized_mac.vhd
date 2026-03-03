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