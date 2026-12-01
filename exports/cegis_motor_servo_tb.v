// Auto-generated Golden-Vector Verilog Testbench for cegis_motor_servo
`timescale 1ns / 1ps

module cegis_motor_servo_tb;
    reg clk = 0;
    reg rst_n = 0;
    reg en = 0;
    reg [95:0] i_down_flat = 0;
    wire [95:0] o_l0_flat;
    wire [15:0] out_word;
    integer errors = 0;

    always #5 clk = ~clk;

    cegis_motor_servo dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .i_down_flat(i_down_flat),
        .o_l0_flat(o_l0_flat),
        .out_word(out_word)
    );

    initial begin
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h2D1F4C204E38536D74037403;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 0: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h4CCF1C690C6A03C231003100;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 1: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h292920217B555D3C3A1E3A1E;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 2: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h2B242C5E28356489191B191B;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 3: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h3598112648C349C82C6F2C6F;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 4: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h5E3655B73F6661F045114511;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 5: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h791B76F03725120A06840684;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 6: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        rst_n = 0; en = 0; #10; rst_n = 1; en = 1;
        i_down_flat = 96'h154166D44E7C4AA0075D075D;
        repeat (4) @(posedge clk); #1;
        if (out_word !== 16'h0000) begin
            $display("FAIL vec 7: got=%h exp=0000", out_word);
            errors = errors + 1;
        end
        if (errors == 0)
            $display("PASS: 8/8 golden vectors matched bit-exact.");
        $finish;
    end
endmodule
