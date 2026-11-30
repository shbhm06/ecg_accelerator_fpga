`timescale 1ns / 1ps
// =============================================================================
// tb_ecg_wrapper - self-checking AXI4-Stream testbench (24 windows)
//
// Proper AXI handshakes: a sample is transferred when tvalid && tready at a
// rising edge; tvalid/tdata are only changed after a transfer.
// Plusarg +stress=<seed> : random tvalid gaps and random m_axis_tready stalls.
// Prints per-window result and cycles per window, then the final accuracy.
// =============================================================================
module tb_ecg_wrapper;

    reg         aclk;
    reg         aresetn;

    reg  [15:0] s_axis_tdata;
    reg         s_axis_tvalid;
    wire        s_axis_tready;

    wire [7:0]  m_axis_tdata;
    wire        m_axis_tvalid;
    wire        m_axis_tlast;
    reg         m_axis_tready;

    ecg_axi_wrapper dut (
        .aclk         (aclk),
        .aresetn      (aresetn),
        .s_axis_tdata (s_axis_tdata),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .m_axis_tdata (m_axis_tdata),
        .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tlast (m_axis_tlast),
        .m_axis_tready(m_axis_tready)
    );

    initial aclk = 1'b0;
    always #5 aclk = ~aclk;

    reg [11:0] rom_normal [0:107999];
    reg [11:0] rom_af     [0:107999];
    reg [11:0] rom_other  [0:107999];
    reg [11:0] rom_noise  [0:107999];

    initial begin
        $readmemh("ecg_normal.hex", rom_normal);
        $readmemh("ecg_af.hex",     rom_af);
        $readmemh("ecg_other.hex",  rom_other);
        $readmemh("ecg_noise.hex",  rom_noise);
    end

    localparam integer WINS_PER_CLASS = 6;   
    localparam integer WIN_SAMPLES    = 18000; 
    localparam integer TOTAL_WINS     = 4 * WINS_PER_CLASS;

    integer win, n_samp, result_count, seg_results, correct;
    integer cur_class, win_in_class, base_sample;
    integer stress, seed, cyc, t_start, total_cycles;

    always @(posedge aclk) cyc <= aresetn ? cyc + 1 : 0;
    initial stress = $value$plusargs("stress=%d", seed);

    // Random back-pressure on the result channel in stress mode
    always @(negedge aclk) if (stress) m_axis_tready <= ($random(seed) % 4) != 0;
    wire [1:0] class_out; 

    assign class_out = m_axis_tdata[1:0];

    always @(posedge aclk) begin

        if (m_axis_tvalid && m_axis_tready) begin
            result_count = result_count + 1;
            seg_results  = seg_results  + 1;

            if (class_out == cur_class)
                correct = correct + 1;

            $display("Window %0d: Original value = %0d (%s),  Decision = %0d (%s)  ==>  %s (tlast = %b, %0d cycles)",
                result_count,
                cur_class,
                (cur_class == 0) ? "Normal" :
                (cur_class == 1) ? "AF    " :
                (cur_class == 2) ? "Other " : "Noise ",
                class_out,
                (class_out == 2'd0) ? "Normal" :
                (class_out == 2'd1) ? "AF    " :
                (class_out == 2'd2) ? "Other " : "Noise ",
                (class_out == cur_class) ? "Success" : "Fail   ",
                m_axis_tlast, cyc - t_start);
            total_cycles = total_cycles + (cyc - t_start);
        end
    end

    initial begin

        s_axis_tvalid = 1'b0;
        s_axis_tdata  = 16'd0;
        m_axis_tready = 1'b1;

        result_count = 0;
        correct      = 0;
        total_cycles = 0;
        cur_class    = 0;
        win_in_class = 0;

        for (win = 0; win < TOTAL_WINS; win = win + 1) begin

            cur_class    = win / WINS_PER_CLASS; 
            win_in_class = win % WINS_PER_CLASS;
            base_sample  = win_in_class * WIN_SAMPLES;

            aresetn = 1'b0;
            repeat (20) @(posedge aclk);
            aresetn = 1'b1;
            repeat (5)  @(posedge aclk);

            seg_results = 0;
            n_samp      = 0;
            t_start     = cyc;

            // Producer: present a sample, keep it until it is accepted.
            // Ready is sampled at the negedge (it only changes on posedges).
            @(negedge aclk);
            while (seg_results < 1) begin
                if (n_samp < WIN_SAMPLES) begin
                    case (cur_class)
                        0: s_axis_tdata = {4'b0000, rom_normal[(base_sample + n_samp)]};
                        1: s_axis_tdata = {4'b0000, rom_af    [(base_sample + n_samp)]};
                        2: s_axis_tdata = {4'b0000, rom_other [(base_sample + n_samp)]};
                        3: s_axis_tdata = {4'b0000, rom_noise [(base_sample + n_samp)]};
                    endcase
                    // AXI rule: once tvalid is high it stays high until the transfer
                    if (!s_axis_tvalid)
                        s_axis_tvalid = stress ? (($random(seed) % 3) != 0) : 1'b1;
                    if (s_axis_tvalid && s_axis_tready) begin
                        n_samp = n_samp + 1;        // transferred at the next posedge
                        @(negedge aclk);
                        s_axis_tvalid = 1'b0;       // re-decided for the next sample
                    end else
                        @(negedge aclk);
                end else begin
                    s_axis_tvalid = 1'b0;
                    @(negedge aclk);
                end
            end
            s_axis_tvalid = 1'b0;
        end

        $display("\n==================================================");
        $display("  Final Results: %0d / %0d correct  (%.1f%%)",
                 correct, TOTAL_WINS, (correct * 100.0) / TOTAL_WINS);
        $display("  Average cycles per window (reset to result): %0d", total_cycles / TOTAL_WINS);
        $display("==================================================");
        $finish;
    end

    // Safety timeout
    initial begin
        #(200000000000);
        $display("[TIMEOUT] Only %0d result(s) collected before timeout.", result_count);
        $finish;
    end

endmodule