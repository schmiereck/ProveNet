// Auto-generated Golden-Vector Verilog Testbench for cartpole_l2_mod_cegis
`timescale 1ns / 1ps

module cartpole_l2_mod_cegis_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [127:0] i_down_flat = 0;
    wire [127:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    cartpole_l2_mod_cegis dut (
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
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 0: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000008FFF65FE1BFF33;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hFD97) begin
            $display("FAIL vec 1: got=%h exp=FD97", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FFDE019CFF7601C8;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0670) begin
            $display("FAIL vec 2: got=%h exp=0670", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF7BFE7DFE510072;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hF9F7) begin
            $display("FAIL vec 3: got=%h exp=F9F7", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF6B01730093FED8;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h05CC) begin
            $display("FAIL vec 4: got=%h exp=05CC", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000012AFF9D0153FFAD;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hFE77) begin
            $display("FAIL vec 5: got=%h exp=FE77", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000019F000700D2FF6D;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h001C) begin
            $display("FAIL vec 6: got=%h exp=001C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FEB5FE1300E3FE80;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hF84F) begin
            $display("FAIL vec 7: got=%h exp=F84F", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000009D019F016F00CD;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h067C) begin
            $display("FAIL vec 8: got=%h exp=067C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000FF310048FE64FE74;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0120) begin
            $display("FAIL vec 9: got=%h exp=0120", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h000000000000000001DF0157FEA90051;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h055C) begin
            $display("FAIL vec 10: got=%h exp=055C", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h000000000000000001AEFF3300EA005A;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hFCCF) begin
            $display("FAIL vec 11: got=%h exp=FCCF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000008BFFB7FF210175;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hFEDF) begin
            $display("FAIL vec 12: got=%h exp=FEDF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00000000000000000103FE33006BFEA4;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hF8CF) begin
            $display("FAIL vec 13: got=%h exp=F8CF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00000000000000000010FE73FE78FF41;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hF9CF) begin
            $display("FAIL vec 14: got=%h exp=F9CF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h0000000000000000014E017D00940125;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h05F4) begin
            $display("FAIL vec 15: got=%h exp=05F4", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 16/16 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
