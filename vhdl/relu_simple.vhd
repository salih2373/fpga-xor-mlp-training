library ieee;
use IEEE.STD_LOGIC_1164.all;
use IEEE.numeric_std.all;

entity relu_simple is
    generic(
        NUM_CHANNELS : integer := 4; --- this is number of channels or number of elements
        DATA_WIDTH   : integer := 8; --- this is number of bits per channel
        FRAC_BITS    : integer := 4 --  fix repre should be the same for in/out
    );
    port(
        clk     : in std_logic;
        rst     : in std_logic;

        -- Forward pass
        data_in : in std_logic_vector(NUM_CHANNELS*DATA_WIDTH-1 downto 0);
        valid_in: in std_logic;

        data_out: out std_logic_vector(NUM_CHANNELS*DATA_WIDTH-1 downto 0);
        valid_out : out std_logic;

        -- Backward pass
        grad_output_data  : in std_logic_vector(NUM_CHANNELS*DATA_WIDTH-1 downto 0);
        grad_output_valid : in std_logic;

        grad_input_data   : out std_logic_vector(NUM_CHANNELS*DATA_WIDTH-1 downto 0);
        grad_input_valid  : out std_logic
    );
end relu_simple;

architecture behavioral of relu_simple is
    -- array type for processing channels
    type data_array_t is array (0 to NUM_CHANNELS-1) of signed(DATA_WIDTH-1 downto 0);

    -- Forward pass signals
    signal input_channels : data_array_t;
    signal output_channels: data_array_t;

    -- Backward pass signals
    signal activation_mask : std_logic_vector(NUM_CHANNELS-1 downto 0);
    signal grad_output_channels : data_array_t;
    signal grad_input_channels : data_array_t;

begin
    -- Extract inputs
    gen_extract: for i in 0 to NUM_CHANNELS-1 generate
        input_channels(i) <= signed(data_in((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH));
    end generate;

    -- ReLU logic: output = max(0, input)
    -- Also save activation mask for backward pass
    gen_relu: for i in 0 to NUM_CHANNELS-1 generate
        output_channels(i) <= (others => '0') when input_channels(i) < 0 else input_channels(i);
        activation_mask(i) <= '0' when input_channels(i) < 0 else '1';
    end generate;

    -- Concatenate outputs
    gen_concat: for i in 0 to NUM_CHANNELS-1 generate
        data_out((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH) <= std_logic_vector(output_channels(i));
    end generate;

    -- Valid passthrough (combinational, no latency)
    valid_out <= valid_in;

    -- ========================================
    -- BACKWARD PASS
    -- ========================================

    -- Extract gradient outputs
    gen_grad_extract: for i in 0 to NUM_CHANNELS-1 generate
        grad_output_channels(i) <= signed(grad_output_data((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH));
    end generate;

    -- Gradient computation: grad_input = grad_output × activation_mask
    -- If activation was positive (mask=1), gradient passes through
    -- If activation was zero/negative (mask=0), gradient is zero
    gen_grad_relu: for i in 0 to NUM_CHANNELS-1 generate
        grad_input_channels(i) <= (others => '0') when activation_mask(i) = '0' else grad_output_channels(i);
    end generate;

    -- Concatenate gradient outputs
    gen_grad_concat: for i in 0 to NUM_CHANNELS-1 generate
        grad_input_data((i+1)*DATA_WIDTH-1 downto i*DATA_WIDTH) <= std_logic_vector(grad_input_channels(i));
    end generate;

    -- Gradient valid passthrough (combinational, no latency)
    grad_input_valid <= grad_output_valid;

end behavioral;

