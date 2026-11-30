`timescale 1ns/1ps
// =============================================================================
// tb_dump.v - drives ecg_accelerator_top with one 18000-sample window and dumps
// every hand-over between stages, for comparison with python/rtl_model.
//
// Plusargs:
//   +hex=<file> +win=<n> +out=<dump file>
//   +stress=<seed>   random gaps on ecg_valid and random stalls on result_ready
//                    (omit for full-rate input and an always-ready consumer)
//
// Each line is written only when a word is actually transferred (valid && ready):
//   A <A4> <D4>  |  C1..C4 <ch> <y>  |  L <logits>  |  R <class>
// Timing lines at the end:
//   RESULT_CYCLES <n> : first accepted sample -> accepted result
//   FEED_CYCLES <n>   : first -> last accepted sample (18000 samples)
// =============================================================================
module tb_dump;
    reg clk = 0, rst_n = 0;
    reg ecg_valid = 0, result_ready = 1;
    reg signed [11:0] ecg_sample = 0;
    wire ecg_ready, result_valid; wire [1:0] class_out;
    always #5 clk = ~clk;

    ecg_accelerator_top dut(.clk(clk), .rst_n(rst_n),
        .ecg_valid(ecg_valid), .ecg_ready(ecg_ready), .ecg_sample(ecg_sample),
        .result_valid(result_valid), .result_ready(result_ready), .class_out(class_out));

    reg [11:0] rom [0:107999];
    reg [1023:0] hexfile, outfile;
    integer win, fd, n, seed, stress, cyc, t_first, t_last, t_result, done;
    initial begin
        if (!$value$plusargs("hex=%s", hexfile)) hexfile = "ecg_normal.hex";
        if (!$value$plusargs("win=%d", win)) win = 0;
        if (!$value$plusargs("out=%s", outfile)) outfile = "dump.txt";
        stress = $value$plusargs("stress=%d", seed);
        $readmemh(hexfile, rom);
        fd = $fopen(outfile, "w");
    end

    // ---- monitors: log every transfer -------------------------------------
    always @(posedge clk) if (rst_n) begin
        if (dut.A4_valid)                          $fwrite(fd, "A %0d %0d\n", dut.A4_out, dut.D4_out);
        if (dut.c1_valid_out && dut.c2_ready)      $fwrite(fd, "C1 %0d %0d\n", dut.c1_ch_out, dut.c1_y);
        if (dut.c2_valid_out && dut.c3_ready)      $fwrite(fd, "C2 %0d %0d\n", dut.c2_ch_out, dut.c2_y);
        if (dut.c3_valid_out && dut.c4_ready)      $fwrite(fd, "C3 %0d %0d\n", dut.c3_ch_out, dut.c3_y);
        if (dut.c4_valid_out && dut.dense_ready)   $fwrite(fd, "C4 %0d %0d\n", dut.c4_ch_out, dut.c4_y);
        if (dut.dense_valid && dut.argmax_ready)   $fwrite(fd, "L %0d %0d %0d %0d\n", dut.logit0, dut.logit1, dut.logit2, dut.logit3);
        if (result_valid && result_ready)          $fwrite(fd, "R %0d\n", class_out);
    end

    // ---- cycle counter ---------------------------------------------------------
    always @(posedge clk) cyc <= rst_n ? cyc + 1 : 0;

    // ---- consumer: random stalls in stress mode ------------------------------
    always @(negedge clk) if (stress) result_ready <= ($random(seed) % 4) != 0;

    // ---- producer --------------------------------------------------------------
    // Inputs/ready are sampled at the negedge; a sample is accepted at the next
    // posedge if ecg_valid && ecg_ready (ready only changes on posedges).
    initial begin
        done = 0;
        repeat (20) @(posedge clk); rst_n = 1;
        @(negedge clk);
        n = 0; t_first = -1;
        while (n < 18000) begin
            ecg_sample = rom[win*18000 + n];
            ecg_valid  = stress ? (($random(seed) % 3) != 0) : 1'b1;
            if (ecg_valid && ecg_ready) begin
                if (t_first < 0) t_first = cyc;
                n = n + 1;
            end
            @(negedge clk);
        end
        t_last = cyc;
        ecg_valid = 0;
        wait (done);
        repeat (50000) @(posedge clk);            // let the pipeline drain
        $fwrite(fd, "RESULT_CYCLES %0d\nFEED_CYCLES %0d\n", t_result - t_first, t_last - t_first);
        $fclose(fd); $finish;
    end

    always @(posedge clk) if (rst_n && result_valid && result_ready && !done) begin
        done = 1;
        t_result = cyc;
    end

    initial begin #(20_000_000_000.0); $display("TIMEOUT %s win %0d", hexfile, win); $fclose(fd); $finish; end
endmodule
