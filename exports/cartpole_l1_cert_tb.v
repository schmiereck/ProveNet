// Auto-generated Golden-Vector Verilog Testbench for cartpole_l1_cert
`timescale 1ns / 1ps

module cartpole_l1_cert_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [127:0] i_down_flat = 0;
    wire [127:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    cartpole_l1_cert dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00000000000000000000000000000000;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 0: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000008FFF65FE1BFF33;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hFA3C) begin
            $display("FAIL vec 1: got=%h exp=FA3C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FFDE019CFF7601C8;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0E4C) begin
            $display("FAIL vec 2: got=%h exp=0E4C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF7BFE7DFE510072;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hED46) begin
            $display("FAIL vec 3: got=%h exp=ED46", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF6B01730093FED8;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h05C6) begin
            $display("FAIL vec 4: got=%h exp=05C6", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000012AFF9D0153FFAD;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0838) begin
            $display("FAIL vec 5: got=%h exp=0838", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000019F000700D2FF6D;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0DAE) begin
            $display("FAIL vec 6: got=%h exp=0DAE", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FEB5FE1300E3FE80;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hE506) begin
            $display("FAIL vec 7: got=%h exp=E506", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000009D019F016F00CD;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h1658) begin
            $display("FAIL vec 8: got=%h exp=1658", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF310048FE64FE74;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hF578) begin
            $display("FAIL vec 9: got=%h exp=F578", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h000000000000000001DF0157FEA90051;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h17A4) begin
            $display("FAIL vec 10: got=%h exp=17A4", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h000000000000000001AEFF3300EA005A;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0990) begin
            $display("FAIL vec 11: got=%h exp=0990", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000008BFFB7FF210175;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h033C) begin
            $display("FAIL vec 12: got=%h exp=033C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00000000000000000103FE33006BFEA4;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hF7CE) begin
            $display("FAIL vec 13: got=%h exp=F7CE", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00000000000000000010FE73FE78FF41;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hEF8A) begin
            $display("FAIL vec 14: got=%h exp=EF8A", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000014E017D00940125;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h19CA) begin
            $display("FAIL vec 15: got=%h exp=19CA", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 16/16 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
