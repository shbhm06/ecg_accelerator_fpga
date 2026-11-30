// =============================================================================
// ecg_accelerator_top.v  -  Top-level ECG DNN accelerator (Vivado-synthesisable)
//
// File structure:
//   dwt_fir.v          - db2 FIR filters
//   dwt_4level.v       - 4-level DWT cascade
//   cnn_layers.v       - weight_rom + conv_block (this file's dependencies)
//   dense_layer.v      - FC layer + argmax
//   ecg_accelerator_top.v  - this file
//
// Pipeline:
//   ECG 12-bit @300Hz → DWT4 → A4+D4 @18.75Hz
//   → Conv1[2→10,K=5]+Pool → Conv2[10→24,K=5]+Pool
//   → Conv3[24→24,K=5]+Pool → Conv4[24→24,K=5]+Pool
//   → Dense[264→4] → argmax → class_out @~0.23Hz
//
// Output: 0=Normal  1=AF  2=Other  3=Noise
//
// Flow control: valid/ready handshakes between all stages.
//   ecg_valid && ecg_ready   -> one input sample accepted
//   result_valid && result_ready -> one class accepted (held until then)
// =============================================================================

module ecg_accelerator_top #(
    // Arithmetic right shift on the raw 12-bit ECG input before the DWT.
    // 3 keeps the 4-level DWT in 12-bit range (+-2000 input -> |A4| < ~1000) and puts the CNN
    // input on the same scale as the Python model (x/2000 vs x/8/256).
    parameter INPUT_SHIFT = 3
)(
    input  wire        clk,
    input  wire        rst_n,

    input  wire        ecg_valid,
    output wire        ecg_ready,
    input  wire signed [11:0] ecg_sample,

    output wire        result_valid,
    input  wire        result_ready,
    output wire [1:0]  class_out
);

    wire ecg_fire = ecg_valid && ecg_ready;

    // =========================================================================
    // 1. DWT - 4-level db2 (input pre-scaled by INPUT_SHIFT)
    // =========================================================================
    wire signed [19:0] A4_out, D4_out;
    wire               A4_valid, D4_valid;

    // Scale the input down so the DWT cascade does not saturate (see INPUT_SHIFT)
    wire signed [11:0] ecg_safe = ecg_sample >>> INPUT_SHIFT;

    dwt_4level dwt_inst (
        .clk      (clk),      .rst_n    (rst_n),
        .valid_in (ecg_fire),  .ecg_in  (ecg_safe),
        .A4_out   (A4_out),   .A4_valid (A4_valid),
        .D4_out   (D4_out),   .D4_valid (D4_valid)
    );

    // =========================================================================
    // 2. A4/D4 FIFO + interleaver: A4 (ch0) then D4 (ch1) into Conv1
    //
    // The DWT cannot be paused once a sample is inside it, so an input sample
    // is only accepted while the FIFO has >= 2 free entries. At most one A4/D4
    // pair can be in flight (one pair per 16 inputs, DWT latency 4 cycles),
    // so the FIFO can never overflow.
    // =========================================================================
    localparam FIFO_DEPTH = 4;
    reg signed [23:0] fifo_a4 [0:FIFO_DEPTH-1];
    reg signed [23:0] fifo_d4 [0:FIFO_DEPTH-1];
    reg [1:0]         fifo_wr, fifo_rd;
    reg [2:0]         fifo_count;

    assign ecg_ready = (fifo_count <= FIFO_DEPTH - 2);

    reg signed [23:0] conv1_x;
    reg               conv1_ch;
    reg               conv1_valid;
    wire              conv1_ready;
    reg               ch1_pending;               // A4 sent, D4 of the same pair next

    wire fifo_push   = A4_valid;                 // D4_valid is always simultaneous
    wire c1_slot     = !conv1_valid || conv1_ready;
    wire send_a4     = c1_slot && !ch1_pending && (fifo_count != 0);
    wire send_d4     = c1_slot &&  ch1_pending;
    wire fifo_pop    = send_d4;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_wr     <= 2'd0;
            fifo_rd     <= 2'd0;
            fifo_count  <= 3'd0;
            ch1_pending <= 1'b0;
            conv1_x     <= 24'sd0;
            conv1_ch    <= 1'b0;
            conv1_valid <= 1'b0;
        end else begin
            if (fifo_push) begin
                fifo_a4[fifo_wr] <= {{4{A4_out[19]}}, A4_out};
                fifo_d4[fifo_wr] <= {{4{D4_out[19]}}, D4_out};
                fifo_wr          <= fifo_wr + 2'd1;
            end
            if (fifo_pop)
                fifo_rd <= fifo_rd + 2'd1;
            fifo_count <= fifo_count + (fifo_push ? 3'd1 : 3'd0) - (fifo_pop ? 3'd1 : 3'd0);

            if (conv1_valid && conv1_ready)
                conv1_valid <= 1'b0;
            if (send_a4) begin
                conv1_x     <= fifo_a4[fifo_rd];
                conv1_ch    <= 1'b0;
                conv1_valid <= 1'b1;
                ch1_pending <= 1'b1;
            end else if (send_d4) begin
                conv1_x     <= fifo_d4[fifo_rd];
                conv1_ch    <= 1'b1;
                conv1_valid <= 1'b1;
                ch1_pending <= 1'b0;
            end
        end
    end

    // synthesis translate_off
    always @(posedge clk)
        if (rst_n && fifo_push && !fifo_pop && fifo_count == FIFO_DEPTH)
            $error("A4/D4 FIFO overflow");
    // synthesis translate_on

    // =========================================================================
    // 3. Decentralized Weight ROMs (One for each layer)
    // =========================================================================
    wire [13:0] c1_rom_addr, c2_rom_addr, c3_rom_addr, c4_rom_addr, dense_rom_addr;
    wire        c1_valid_out, c2_valid_out, c3_valid_out, c4_valid_out;
    wire        c2_ready, c3_ready, c4_ready, dense_ready;      // in_ready of each consumer

    wire signed [11:0] c1_rom_data, c2_rom_data, c3_rom_data, c4_rom_data, dense_rom_data;

    // By giving each block its own memory port, the pipeline won't starve
    blk_mem_gen_0 wrom_c1    (.clka(clk), .addra(c1_rom_addr),    .douta(c1_rom_data), .ena(1'b1));
    blk_mem_gen_0 wrom_c2    (.clka(clk), .addra(c2_rom_addr),    .douta(c2_rom_data), .ena(1'b1));
    blk_mem_gen_0 wrom_c3    (.clka(clk), .addra(c3_rom_addr),    .douta(c3_rom_data), .ena(1'b1));
    blk_mem_gen_0 wrom_c4    (.clka(clk), .addra(c4_rom_addr),    .douta(c4_rom_data), .ena(1'b1));
    blk_mem_gen_0 wrom_dense (.clka(clk), .addra(dense_rom_addr), .douta(dense_rom_data), .ena(1'b1));

    // =========================================================================
    // 4. Conv1: 2 in → 10 out, W_BASE=0
    // =========================================================================
    wire [3:0]         c1_ch_out;
    wire signed [23:0] c1_y;

    conv_block #(
        .IN_CH(2), .OUT_CH(10), .W_BASE(0), .BIAS_BASE(100), .OUT_SHIFT(1)
    ) conv1_inst (
        .clk(clk),             .rst_n(rst_n),
        .valid_in(conv1_valid), .in_ready(conv1_ready), .ch_sel_in(conv1_ch),
        .x_in(conv1_x),
        .rom_addr(c1_rom_addr), .rom_data(c1_rom_data), // Using dedicated ROM data
        .valid_out(c1_valid_out), .out_ready(c2_ready), .ch_sel_out(c1_ch_out), .y_out(c1_y)
    );

    // =========================================================================
    // 5. Conv2: 10 in → 24 out, W_BASE=110
    // =========================================================================
    wire [4:0]         c2_ch_out;
    wire signed [23:0] c2_y;

    conv_block #(
        .IN_CH(10), .OUT_CH(24), .W_BASE(110), .BIAS_BASE(1310), .OUT_SHIFT(0)
    ) conv2_inst (
        .clk(clk),               .rst_n(rst_n),
        .valid_in(c1_valid_out),  .in_ready(c2_ready), .ch_sel_in(c1_ch_out[3:0]),
        .x_in(c1_y),
        .rom_addr(c2_rom_addr),   .rom_data(c2_rom_data), // Using dedicated ROM data
        .valid_out(c2_valid_out), .out_ready(c3_ready), .ch_sel_out(c2_ch_out), .y_out(c2_y)
    );

    // =========================================================================
    // 6. Conv3: 24 in → 24 out, W_BASE=1334
    // =========================================================================
    wire [4:0]         c3_ch_out;
    wire signed [23:0] c3_y;

    conv_block #(
        .IN_CH(24), .OUT_CH(24), .W_BASE(1334), .BIAS_BASE(4214), .OUT_SHIFT(0)
    ) conv3_inst (
        .clk(clk),               .rst_n(rst_n),
        .valid_in(c2_valid_out),  .in_ready(c3_ready), .ch_sel_in(c2_ch_out[4:0]),
        .x_in(c2_y),
        .rom_addr(c3_rom_addr),   .rom_data(c3_rom_data), // Using dedicated ROM data
        .valid_out(c3_valid_out), .out_ready(c4_ready), .ch_sel_out(c3_ch_out), .y_out(c3_y)
    );

    // =========================================================================
    // 7. Conv4: 24 in → 24 out, W_BASE=4238
    // =========================================================================
    wire [4:0]         c4_ch_out;
    wire signed [23:0] c4_y;

    conv_block #(
        .IN_CH(24), .OUT_CH(24), .W_BASE(4238), .BIAS_BASE(7118), .OUT_SHIFT(1)
    ) conv4_inst (
        .clk(clk),               .rst_n(rst_n),
        .valid_in(c3_valid_out),  .in_ready(c4_ready), .ch_sel_in(c3_ch_out[4:0]),
        .x_in(c3_y),
        .rom_addr(c4_rom_addr),   .rom_data(c4_rom_data), // Using dedicated ROM data
        .valid_out(c4_valid_out), .out_ready(dense_ready), .ch_sel_out(c4_ch_out), .y_out(c4_y)
    );

    // =========================================================================
    // 8. Dense layer + argmax
    // =========================================================================
    wire signed [31:0] logit0, logit1, logit2, logit3;
    wire               dense_valid, argmax_ready;

    dense_layer #(
        .IN_SIZE(264), .OUT_SIZE(4), .W_BASE(7142), .DATA_W(24)
    ) dense_inst (
        .clk(clk),               .rst_n(rst_n),
        .valid_in(c4_valid_out),  .in_ready(dense_ready), .x_in(c4_y),
        .rom_addr(dense_rom_addr), .rom_data(dense_rom_data), // Using dedicated ROM data
        .logit0(logit0), .logit1(logit1),
        .logit2(logit2), .logit3(logit3),
        .valid_out(dense_valid), .out_ready(argmax_ready)
    );

    argmax4 argmax_inst (
        .clk(clk),             .rst_n(rst_n),
        .valid_in(dense_valid), .in_ready(argmax_ready),
        .logit0(logit0), .logit1(logit1),
        .logit2(logit2), .logit3(logit3),
        .class_out(class_out), .valid_out(result_valid), .out_ready(result_ready)
    );

endmodule
