-- ============================================================================
-- Mean Squared Error (MSE) Loss Function
-- ============================================================================
-- Implements MSE loss computation and gradient for training
--
-- Loss Computation:
--   MSE = (1/N) × Σ(prediction[i] - target[i])²
--
-- Gradient Computation (for backpropagation):
--   ∂Loss/∂prediction[i] = (2/N) × (prediction[i] - target[i])
--
-- For simplicity (fixed-point arithmetic), we use N=1 (single sample):
--   Loss = Σ(pred[i] - target[i])²
--   Gradient = 2 × (pred[i] - target[i])
--
-- ============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity mse_loss is
    generic(
        -- Input dimensions
        NUM_OUTPUTS      : integer := 2;    -- Number of output values to compare

        -- Bit widths
        DATA_WIDTH       : integer := 16;   -- Bit width of predictions and targets
        LOSS_WIDTH       : integer := 32;   -- Bit width of loss value (needs to be larger)
        ACCUM_WIDTH      : integer := 48;   -- Accumulator width for squared errors

        -- Fixed-point configuration
        DATA_FRAC_BITS   : integer := 4;    -- Fractional bits in input data
        LOSS_FRAC_BITS   : integer := 8;    -- Fractional bits in loss (more precision)

        -- Computation mode
        COMPUTE_LOSS_G   : boolean := true  -- Set false to only compute gradient (saves resources)
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- Input interface
        prediction_vector : in std_logic_vector(NUM_OUTPUTS * DATA_WIDTH - 1 downto 0);
        target_vector     : in std_logic_vector(NUM_OUTPUTS * DATA_WIDTH - 1 downto 0);
        compute_valid     : in std_logic;  -- Start computation

        -- Loss output (forward pass)
        loss_value        : out std_logic_vector(LOSS_WIDTH - 1 downto 0);
        loss_valid        : out std_logic;

        -- Gradient output (backward pass)
        grad_prediction_vector : out std_logic_vector(NUM_OUTPUTS * DATA_WIDTH - 1 downto 0);
        grad_valid             : out std_logic;

        -- Status
        ready             : out std_logic
    );
end mse_loss;

architecture behavioral of mse_loss is

    -- State machine for computation
    type state_t is (IDLE, COMPUTING, LOSS_READY, GRAD_READY, DONE);
    signal state : state_t := IDLE;

    -- Arrays for predictions and targets
    type data_array_t is array (0 to NUM_OUTPUTS-1) of signed(DATA_WIDTH-1 downto 0);
    signal predictions : data_array_t;
    signal targets     : data_array_t;
    signal errors      : data_array_t;  -- prediction - target
    signal gradients   : data_array_t;  -- 2 × error

    -- Accumulator for loss computation
    signal loss_accum : signed(ACCUM_WIDTH-1 downto 0) := (others => '0');

    -- Computation counter
    signal compute_idx : integer range 0 to NUM_OUTPUTS - 1 := 0;

    -- Intermediate signals for squared error calculation
    signal error_squared : signed(2*DATA_WIDTH-1 downto 0);

begin

    -- ========================================================================
    -- Main FSM Process
    -- ========================================================================
    process(clk)
        variable error_temp : signed(DATA_WIDTH-1 downto 0);
        variable squared_temp : signed(2*DATA_WIDTH-1 downto 0);
        variable scaled_loss : signed(ACCUM_WIDTH-1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= IDLE;
                loss_valid <= '0';
                grad_valid <= '0';
                ready <= '1';
                loss_accum <= (others => '0');
                compute_idx <= 0;

            else
                -- Default signal values
                loss_valid <= '0';
                grad_valid <= '0';

                case state is

                    when IDLE =>
                        ready <= '1';
                        loss_accum <= (others => '0');
                        compute_idx <= 0;

                        if compute_valid = '1' then
                            -- Latch inputs
                            for i in 0 to NUM_OUTPUTS-1 loop
                                predictions(i) <= signed(prediction_vector((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH));
                                targets(i) <= signed(target_vector((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH));
                            end loop;

                            state <= COMPUTING;
                            ready <= '0';
                        end if;

                    when COMPUTING =>
                        -- Compute error for current index
                        error_temp := predictions(compute_idx) - targets(compute_idx);
                        errors(compute_idx) <= error_temp;

                        -- Gradient is 2 × error (shift left by 1)
                        gradients(compute_idx) <= shift_left(error_temp, 1);

                        -- Compute squared error for loss if enabled
                        if COMPUTE_LOSS_G then
                            squared_temp := error_temp * error_temp;

                            -- Accumulate squared error
                            -- Need to adjust fractional bits: error has 2*DATA_FRAC_BITS,
                            -- need to scale to LOSS_FRAC_BITS
                            if 2*DATA_FRAC_BITS >= LOSS_FRAC_BITS then
                                -- Shift right to reduce fractional bits
                                scaled_loss := resize(shift_right(squared_temp, 2*DATA_FRAC_BITS - LOSS_FRAC_BITS), ACCUM_WIDTH);
                            else
                                -- Shift left to increase fractional bits
                                scaled_loss := resize(shift_left(squared_temp, LOSS_FRAC_BITS - 2*DATA_FRAC_BITS), ACCUM_WIDTH);
                            end if;

                            loss_accum <= loss_accum + scaled_loss;
                        end if;

                        -- Move to next output
                        if compute_idx = NUM_OUTPUTS - 1 then
                            if COMPUTE_LOSS_G then
                                state <= LOSS_READY;
                            else
                                state <= GRAD_READY;
                            end if;
                        else
                            compute_idx <= compute_idx + 1;
                        end if;

                    when LOSS_READY =>
                        -- Output loss value
                        loss_value <= std_logic_vector(resize(loss_accum, LOSS_WIDTH));
                        loss_valid <= '1';
                        state <= GRAD_READY;

                    when GRAD_READY =>
                        -- Output gradients
                        for i in 0 to NUM_OUTPUTS-1 loop
                            grad_prediction_vector((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH) <= std_logic_vector(gradients(i));
                        end loop;
                        grad_valid <= '1';
                        state <= DONE;

                    when DONE =>
                        -- Hold outputs for one cycle, then return to IDLE
                        state <= IDLE;

                end case;
            end if;
        end if;
    end process;

end behavioral;
