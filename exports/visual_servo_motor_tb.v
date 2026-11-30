// Auto-generated Golden-Vector Verilog Testbench for visual_servo_motor
`timescale 1ns / 1ps

module visual_servo_motor_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [95:0] i_down_flat = 0;
    wire [95:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    visual_servo_motor dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000200030006000200040003;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 0: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000000010002000500030005;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 1: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000100010002000200040005;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 2: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000000030003000500040006;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 3: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000100010002000100020002;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 4: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000000010001000200050003;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 5: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000000010003000200020005;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 6: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h000100010003000600020006;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 7: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 8/8 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
