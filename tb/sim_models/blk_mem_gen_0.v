// Behavioral model of the Vivado Block Memory Generator ROM (READ_LATENCY=1, no output regs)
module blk_mem_gen_0 (input wire clka, input wire ena, input wire [13:0] addra, output reg [11:0] douta);
    reg [11:0] mem [0:8201];
    initial $readmemh("weights.mem", mem);
    always @(posedge clka) if (ena) douta <= mem[addra];
endmodule
