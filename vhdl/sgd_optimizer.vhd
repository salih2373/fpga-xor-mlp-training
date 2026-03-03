-- ============================================================================
-- Stochastic Gradient Descent (SGD) Optimizer - Vanilla (No Momentum)
-- ============================================================================
-- Implements vanilla SGD weight update:
--   weight_new = weight_old - learning_rate × gradient
--
-- Design Philosophy:
--   - Streaming: Processes one gradient at a time
--   - No internal parameter storage (parameters stored externally)
--   - Configurable learning rate via generic
--   - Fixed-point arithmetic throughout
--
-- Operation:
--   1. Receive gradient and current parameter value
--   2. Compute: param_new = param_old - lr × gradient
--   3. Output updated parameter
--
-- Future Enhancement:
--   - Can add momentum support later (requires velocity storage)
--
-- ============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;

entity sgd_optimizer is
    generic(
        -- Parameter dimensions (for address width calculation)
        MAX_PARAMS       : integer := 64;   -- Maximum number of parameters

        -- Bit widths
        PARAM_WIDTH      : integer := 16;   -- Bit width of parameters (weights/biases)
        GRAD_WIDTH       : integer := 16;   -- Bit width of gradients

        -- Fixed-point configuration
        PARAM_FRAC_BITS  : integer := 4;    -- Fractional bits in parameters
        GRAD_FRAC_BITS   : integer := 4;    -- Fractional bits in gradients
        LR_FRAC_BITS     : integer := 8;    -- Fractional bits in learning rate (higher precision)

        -- Learning rate (fixed-point value)
        -- Example: For LR_FRAC_BITS=8, LR=25 means 25/256 ≈ 0.1
        LEARNING_RATE    : integer := 25    -- Learning rate in fixed-point
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- Input interface (gradient and current parameter)
        gradient_data  : in std_logic_vector(GRAD_WIDTH - 1 downto 0);
        param_in_data  : in std_logic_vector(PARAM_WIDTH - 1 downto 0);
        param_addr     : in std_logic_vector(clog2(MAX_PARAMS) - 1 downto 0);  -- Which parameter
        update_valid   : in std_logic;  -- Start update computation

        -- Output interface (updated parameter)
        param_out_data  : out std_logic_vector(PARAM_WIDTH - 1 downto 0);
        param_out_addr  : out std_logic_vector(clog2(MAX_PARAMS) - 1 downto 0);
        param_out_valid : out std_logic;

        -- Status
        ready : out std_logic
    );
end sgd_optimizer;

architecture behavioral of sgd_optimizer is

    -- State machine
    type state_t is (IDLE, MULTIPLY, SCALE, UPDATE, OUTPUT);
    signal state : state_t := IDLE;

    -- Registers for current update
    signal current_gradient : signed(GRAD_WIDTH - 1 downto 0) := (others => '0');
    signal current_param    : signed(PARAM_WIDTH - 1 downto 0) := (others => '0');
    signal current_addr     : std_logic_vector(clog2(MAX_PARAMS) - 1 downto 0) := (others => '0');

    -- Updated parameter
    signal new_param : signed(PARAM_WIDTH - 1 downto 0) := (others => '0');

    -- Learning rate as signed value
    constant lr_value : signed(LR_FRAC_BITS downto 0) := to_signed(LEARNING_RATE, LR_FRAC_BITS + 1);

    -- Intermediate computation signals
    signal lr_times_grad : signed(GRAD_WIDTH + LR_FRAC_BITS downto 0) := (others => '0');
    signal grad_scaled   : signed(PARAM_WIDTH - 1 downto 0) := (others => '0');

    -- Saturation function for overflow protection
    function saturate(value : signed; width : integer) return signed is
        variable max_val : signed(width - 1 downto 0);
        variable min_val : signed(width - 1 downto 0);
        variable result  : signed(width - 1 downto 0);
    begin
        max_val := to_signed(2**(width - 1) - 1, width);
        min_val := to_signed(-2**(width - 1), width);

        if value > max_val then
            return max_val;
        elsif value < min_val then
            return min_val;
        else
            return resize(value, width);
        end if;
    end function;

begin

    -- ========================================================================
    -- Main FSM Process
    -- ========================================================================
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= IDLE;
                ready <= '1';
                param_out_valid <= '0';
                current_gradient <= (others => '0');
                current_param <= (others => '0');
                current_addr <= (others => '0');
                new_param <= (others => '0');

            else
                -- Default signal values
                param_out_valid <= '0';

                case state is

                    when IDLE =>
                        ready <= '1';

                        if update_valid = '1' then
                            -- Latch inputs
                            current_gradient <= signed(gradient_data);
                            current_param <= signed(param_in_data);
                            current_addr <= param_addr;
                            ready <= '0';
                            state <= MULTIPLY;
                        end if;

                    when MULTIPLY =>
                        -- Step 1: Compute lr × gradient
                        lr_times_grad <= lr_value * current_gradient;
                        state <= SCALE;

                    when SCALE =>
                        -- Step 2: Scale back to PARAM_WIDTH by removing LR_FRAC_BITS
                        -- lr × gradient has fractional bits: LR_FRAC_BITS + GRAD_FRAC_BITS
                        -- We want PARAM_FRAC_BITS in the result
                        -- So we need to shift right by: LR_FRAC_BITS + (GRAD_FRAC_BITS - PARAM_FRAC_BITS)

                        if GRAD_FRAC_BITS >= PARAM_FRAC_BITS then
                            -- Gradient has more/equal fractional bits
                            grad_scaled <= saturate(
                                shift_right(lr_times_grad, LR_FRAC_BITS + (GRAD_FRAC_BITS - PARAM_FRAC_BITS)),
                                PARAM_WIDTH
                            );
                        else
                            -- Gradient has fewer fractional bits (shouldn't happen in our config, but handle it)
                            grad_scaled <= saturate(
                                shift_right(lr_times_grad, LR_FRAC_BITS - (PARAM_FRAC_BITS - GRAD_FRAC_BITS)),
                                PARAM_WIDTH
                            );
                        end if;

                        state <= UPDATE;

                    when UPDATE =>
                        -- Step 3: Update parameter with saturation
                        new_param <= saturate(current_param - grad_scaled, PARAM_WIDTH);
                        state <= OUTPUT;

                    when OUTPUT =>
                        -- Output updated parameter
                        param_out_data <= std_logic_vector(new_param);
                        param_out_addr <= current_addr;
                        param_out_valid <= '1';

                        state <= IDLE;

                end case;
            end if;
        end if;
    end process;

end behavioral;
