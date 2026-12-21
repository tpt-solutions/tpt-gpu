//==============================================================================
// tpt_fp32_tb.sv — Unit test for the binary32 helpers in tpt_pkg
//==============================================================================
// TPT GPU — Tensor Processing Technology
// License: Apache License 2.0 (with Express Patent Grant)
//
// Checks fp32_add/sub/mul/div, real_to_fp32, fp32_to_real against known
// IEEE-754 binary32 results. The ALU and tensor unit depend on these, and the
// core/silicon benches do not execute every FP path, so this is the direct test.
// Exits with a fatal error (non-zero status) if any check fails.
//==============================================================================

`timescale 1ns/1ps

module tpt_fp32_tb;
  import tpt_pkg::*;

  integer pass_count = 0;
  integer fail_count = 0;

  task automatic check(input string name, input logic [31:0] got, input logic [31:0] want);
    if (got === want) begin
      pass_count++;
    end else begin
      fail_count++;
      $display("FAIL %s: got %h want %h", name, got, want);
    end
  endtask

  initial begin
    check("1+2",            fp32_add(32'h3F800000, 32'h40000000), 32'h40400000);
    check("1-1",            fp32_sub(32'h3F800000, 32'h3F800000), 32'h00000000);
    check("pi*0.5",         fp32_mul(32'h40490FDB, 32'h3F000000), 32'h3FC90FDB);
    check("1/2",            fp32_div(32'h3F800000, 32'h40000000), 32'h3F000000);
    check("1+2^-24 tie->1", fp32_add(32'h3F800000, 32'h33800000), 32'h3F800000);
    check("minnorm*0.5",    fp32_mul(32'h00800000, 32'h3F000000), 32'h00400000);
    check("minsub*0.5 tie", fp32_mul(32'h00000001, 32'h3F000000), 32'h00000000);
    check("max+max=inf",    fp32_add(32'h7F7FFFFF, 32'h7F7FFFFF), 32'h7F800000);
    check("sqrt(2)",        real_to_fp32($sqrt(fp32_to_real(32'h40000000))), 32'h3FB504F3);
    check("i2f(3)",         real_to_fp32($itor(3)), 32'h40400000);
    check("f2i(-2.5)",      $rtoi(fp32_to_real(32'hC0200000)), 32'hFFFFFFFE);
    check("nan+1 is nan",   fp32_add(32'h7FC00000, 32'h3F800000) & 32'h7F800000, 32'h7F800000);

    $display("tpt_fp32_tb: %0d passed, %0d failed", pass_count, fail_count);
    if (fail_count != 0) $fatal(1, "tpt_fp32_tb: %0d check(s) failed", fail_count);
    $finish;
  end

endmodule : tpt_fp32_tb
