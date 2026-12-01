// Auto-generated Golden-Vector Verilog Testbench for visual_servo_3d_motor
`timescale 1ns / 1ps

module visual_servo_3d_motor_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [127:0] i_down_flat = 0;
    wire [127:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    visual_servo_3d_motor dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00030004000400020001000200030002;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 0: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00030001000300010004000400030003;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 1: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00030006000300030004000100030004;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 2: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00040006000300020003000400020004;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 3: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00040003000100040003000100040001;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'hFFFF) begin
            $display("FAIL vec 4: got=%h exp=FFFF", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00030000000400010002000300020004;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 5: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00040004000200020001000100010003;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0001) begin
            $display("FAIL vec 6: got=%h exp=0001", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 128'h00020004000200020001000100010001;
        repeat (6) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 7: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 8/8 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
