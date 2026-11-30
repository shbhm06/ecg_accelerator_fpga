// =============================================================================
// ecg_axi_wrapper  -  AXI4-Stream shell around ecg_accelerator_top
//
//   S_AXIS : one 12-bit ECG sample per beat (tdata[11:0]); tready comes from
//            the accelerator's own flow control (no fixed throttle).
//   M_AXIS : one class per beat (tdata[1:0]), TLAST on every beat; held
//            until tready.
// =============================================================================
module ecg_axi_wrapper (
    input  wire        aclk,
    input  wire        aresetn,

    // S_AXIS - PS sends ECG samples to PL
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,

    // M_AXIS - PL sends result back to PS
    output wire [7:0]  m_axis_tdata,
    output wire        m_axis_tvalid,
    output wire        m_axis_tlast,
    input  wire        m_axis_tready
);
    wire [1:0] class_out;

    ecg_accelerator_top dut (
        .clk          (aclk),
        .rst_n        (aresetn),
        .ecg_valid    (s_axis_tvalid),
        .ecg_ready    (s_axis_tready),
        .ecg_sample   (s_axis_tdata[11:0]),
        .result_valid (m_axis_tvalid),
        .result_ready (m_axis_tready),
        .class_out    (class_out)
    );

    assign m_axis_tdata = {6'b0, class_out};
    assign m_axis_tlast = m_axis_tvalid;      // each result is its own DMA packet
endmodule
