`timescale 1ns/1ps
// Drives ecg_accelerator_top with one 18000-sample window (sample every GAP cycles,
// like ecg_axi_wrapper) and dumps every intermediate stream for comparison.
module tb_dump;
    parameter GAP = 51;
    reg clk = 0, rst_n = 0, ecg_valid = 0;
    reg signed [11:0] ecg_sample = 0;
    wire result_valid; wire [1:0] class_out;
    always #5 clk = ~clk;
    ecg_accelerator_top dut(.clk(clk), .rst_n(rst_n), .ecg_valid(ecg_valid), .ecg_sample(ecg_sample),
                            .result_valid(result_valid), .class_out(class_out));
    reg [11:0] rom [0:107999];
    reg [1023:0] hexfile, outfile; integer win, fd, n, done;
    initial begin
        if (!$value$plusargs("hex=%s", hexfile)) hexfile = "ecg_normal.hex";
        if (!$value$plusargs("win=%d", win)) win = 0;
        if (!$value$plusargs("out=%s", outfile)) outfile = "dump.txt";
        $readmemh(hexfile, rom);
        fd = $fopen(outfile, "w");
    end
    always @(posedge clk) if (rst_n) begin
        if (dut.A4_valid) $fwrite(fd, "A %0d %0d\n", dut.A4_out, dut.D4_out);
        if (dut.c1_valid_out) $fwrite(fd, "C1 %0d %0d\n", dut.c1_ch_out, dut.c1_y);
        if (dut.c2_valid_out) $fwrite(fd, "C2 %0d %0d\n", dut.c2_ch_out, dut.c2_y);
        if (dut.c3_valid_out) $fwrite(fd, "C3 %0d %0d\n", dut.c3_ch_out, dut.c3_y);
        if (dut.c4_valid_out) $fwrite(fd, "C4 %0d %0d\n", dut.c4_ch_out, dut.c4_y);
        if (dut.dense_valid) $fwrite(fd, "L %0d %0d %0d %0d\n", dut.logit0, dut.logit1, dut.logit2, dut.logit3);
        if (result_valid) $fwrite(fd, "R %0d\n", class_out);
    end
    initial begin
        repeat (20) @(posedge clk); rst_n = 1; repeat (5) @(posedge clk);
        for (n = 0; n < 18000; n = n + 1) begin
            @(negedge clk); ecg_sample = rom[win*18000 + n]; ecg_valid = 1;
            @(negedge clk); ecg_valid = 0;
            repeat (GAP - 2) @(negedge clk);
        end
        repeat (20000) @(posedge clk);
        $fclose(fd); $finish;
    end
endmodule
