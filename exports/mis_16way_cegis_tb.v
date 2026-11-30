// Auto-generated Golden-Vector Verilog Testbench for mis_16way_cegis
`timescale 1ns / 1ps

module mis_16way_cegis_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [63:0] i_down_flat = 0;
    wire [63:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    mis_16way_cegis dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h330DB10270EF0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0C10) begin
            $display("FAIL vec 0: got=%h exp=0C10", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'hF2E4369ACE3A0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0101) begin
            $display("FAIL vec 1: got=%h exp=0101", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'hCE2C87CC57370000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h2000) begin
            $display("FAIL vec 2: got=%h exp=2000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h300A05E466D50000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h8800) begin
            $display("FAIL vec 3: got=%h exp=8800", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'hBF7DD7A622CB0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 4: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h3AB00EE31E490000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'hC104) begin
            $display("FAIL vec 5: got=%h exp=C104", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h790379C9693E0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h8600) begin
            $display("FAIL vec 6: got=%h exp=8600", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h91576AD58BC80000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0420) begin
            $display("FAIL vec 7: got=%h exp=0420", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h89C73EC2C37B0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 8: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h3532B3C73E9E0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h4000) begin
            $display("FAIL vec 9: got=%h exp=4000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h9C324EC57C600000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0108) begin
            $display("FAIL vec 10: got=%h exp=0108", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h3720F900A3040000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h00DB) begin
            $display("FAIL vec 11: got=%h exp=00DB", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'hBF05074FBFC80000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h4030) begin
            $display("FAIL vec 12: got=%h exp=4030", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'hFD6317F5A61E0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 13: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h0AC8BEC72C8C0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h4130) begin
            $display("FAIL vec 14: got=%h exp=4130", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 64'h66335AC1B37D0000;
        repeat (5) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 15: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 16/16 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
