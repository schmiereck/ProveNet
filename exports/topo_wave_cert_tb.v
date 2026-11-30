// Auto-generated Golden-Vector Verilog Testbench for topo_wave_cert
`timescale 1ns / 1ps

module topo_wave_cert_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [575:0] i_down_flat = 0;
    wire [575:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    topo_wave_cert dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h00010000000000010000000000010001000000000000000000010001000000010001000000010000000100010001000100010001000000000000FFFF000100010001000100010000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 0: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0001000100010001000100010001000100010000000100010001FFFF0001000100010001000100010000000100010000000100000001000000000000000000010001000100010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 1: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h000000010001000100000001000000000000000100010000000000000001000100010001000100010000000100000001FFFF00010001000000000000000100010000000000010000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 2: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h000000000001FFFF00010001000100010000000000010000000000000000000000010001000000000001000000010000000000010001000000000001000100000001000100000001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 3: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h00010000000000010001000000010000000100010001000000000001000100010001000100010001000100010001000100000001000000010001FFFF000000010001000100010000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 4: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0000000100000000000100010000000100000000000000000000000000010001000000000001000100010001000100010001FFFF0000000000010000000100010001000100000000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 5: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h000100000001000000000000000000010001000100010001000000010000000100000001000000000000000100000000000000010001000000000001FFFF00010001000000010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 6: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h00000001000100000001000100010000000100010000000000010000000100010001000100010000000000010000FFFF000100010000000100010000000100000000000100010000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 7: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0001000000010001000000000000000100010000FFFF0001000100010001000100010001000000010001000000000001000100010001000100010000000000010000000000000001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 8: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h00000000000000010001000000010000000100000000FFFF000100000001000100010001000000010000000100000000000000010000000100010000000100010001000100010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 9: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0001000100010001000000000001000100010001000000010000000000010001000100010001FFFF0001000000000001000000000000000000010001000100010001000100010000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 10: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0001000000010001000000010000000000000001000000010001FFFF0000000000000001000000000001000100010001000100000001000100000000000100010000000100000001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 11: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h000100000000000000010001000100010001000000010001000100010001FFFF00000000000100010000000100010001000100000000000100010001000100010000000000010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 12: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0000000000010001000000010001000000010000000000010000000100010000000000010001FFFF0001000100010001000100010000000100000000000100000001000100000000;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 13: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0000000000010001FFFF0000000100010001000000010001000000010000000100010000000000000001000100010000000100010000000000010000000000000001000000010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 14: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 576'h0001000100010001000100000001000000000001000000010001000100010001000000000000FFFF0000000000010001000000010001000100010001000100000000000100010001;
        repeat (16) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 15: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 16/16 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
