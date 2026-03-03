----------------------------------------------------------------------------------
-- Valid Pulse Filter
-- Converts a multi-cycle valid signal to a single-cycle pulse
--
-- Purpose:
--   Some components (like conv layers) hold valid_out high for multiple cycles
--   with the same data for testbench visibility. However, when connected to
--   AXI4-Stream components like elastic buffers, this causes duplicate data
--   to be sampled on each cycle.
--
--   This filter detects the rising edge of valid_in and outputs a single-cycle
--   pulse on valid_out, preventing downstream components from sampling duplicates.
--
-- Usage:
--   Insert between producer (conv) and consumer (buffer):
--   conv.valid_out -> filter.valid_in
--   filter.valid_out -> buffer.valid_in
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity valid_pulse_filter is
    port(
        clk       : in  std_logic;
        rst       : in  std_logic;

        -- Input (from producer, may be multi-cycle)
        valid_in  : in  std_logic;

        -- Output (single-cycle pulse on rising edge)
        valid_out : out std_logic
    );
end valid_pulse_filter;

architecture behavioral of valid_pulse_filter is
    signal valid_prev : std_logic := '0';
begin

    process(clk, rst)
    begin
        if rst = '1' then
            valid_prev <= '0';
            valid_out  <= '0';

        elsif rising_edge(clk) then
            -- Detect rising edge: valid_in is high but wasn't high last cycle
            if valid_in = '1' and valid_prev = '0' then
                valid_out <= '1';  -- Pulse output for 1 cycle
            else
                valid_out <= '0';
            end if;

            -- Remember previous state
            valid_prev <= valid_in;
        end if;
    end process;

end behavioral;
