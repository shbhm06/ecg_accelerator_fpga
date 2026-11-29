module ecg_axi_wrapper (
    input  wire        aclk,
    input  wire        aresetn,

    // S_AXIS - PS sends ECG samples to PL
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,

    // M_AXIS - PL sends result back to PS
    output reg  [7:0]  m_axis_tdata,
    output reg         m_axis_tvalid,
    output wire        m_axis_tlast, 
    input  wire        m_axis_tready
);
    wire result_valid;
    wire [1:0] class_out;

    // --- 1. The Throttling Logic ---
    // Mimics the simulation: wait 50 cycles after accepting a sample
    reg [5:0] wait_cnt;
    reg       ready_reg;

    always @(posedge aclk) begin
        if (!aresetn) begin
            wait_cnt  <= 6'd0;
            ready_reg <= 1'b1;
        end else begin
            if (s_axis_tvalid && ready_reg) begin
                ready_reg <= 1'b0;  // Close the gate
                wait_cnt  <= 6'd50; // Start the 50-clock timer
            end else if (wait_cnt > 0) begin
                wait_cnt <= wait_cnt - 1;
                if (wait_cnt == 1) begin
                    ready_reg <= 1'b1; // Timer done, open the gate
                end
            end
        end
    end

    // Only tell the DMA we are ready when the timer allows it
    assign s_axis_tready = ready_reg;

    // Instantiate the CNN
    ecg_accelerator_top dut (
        .clk         (aclk),
        .rst_n       (aresetn),
        .ecg_valid   (s_axis_tvalid & ready_reg),
        .ecg_sample  (s_axis_tdata[11:0]),
        .result_valid(result_valid),
        .class_out   (class_out)
    );

    // --- 2. The TLAST Fix ---
    // PYNQ will automatically terminate when it receives exactly 24 bytes.
    // Tying this to 0 prevents the DMA from aborting the array early.
    assign m_axis_tlast = m_axis_tvalid;

    always @(posedge aclk) begin
        if (!aresetn) begin
            m_axis_tvalid <= 1'b0;
            m_axis_tdata  <= 8'h0;
        end else begin
            m_axis_tvalid <= 1'b0;
            if (result_valid) begin
                m_axis_tdata  <= {6'b0, class_out};
                m_axis_tvalid <= 1'b1;
            end else if (m_axis_tready) begin
                m_axis_tvalid <= 1'b0;
            end
        end
    end
endmodule