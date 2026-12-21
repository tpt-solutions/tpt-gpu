//==============================================================================
// tpt_tb.sv — TPT Core Testbench
//==============================================================================
// TPT GPU — Tensor Processing Technology
// License: Apache License 2.0 (with Express Patent Grant)
//
// Self-checking simulation testbench for the TPT core.
// Loads instruction and data memories from hex files,
// runs the simulation, and verifies results.
//==============================================================================

module tpt_tb;

  import tpt_pkg::*;

  //--------------------------------------------------------------------------
  // Clock and reset
  //--------------------------------------------------------------------------
  logic clk;
  logic rst_n;

  always #5 clk = ~clk;  // 100 MHz clock

  //--------------------------------------------------------------------------
  // DUT interface
  //--------------------------------------------------------------------------
  logic [31:0] imem_addr;
  logic [31:0] imem_rdata;
  logic        imem_req;
  logic        imem_ack;

  logic [31:0] dmem_addr;
  logic        dmem_req;
  logic        dmem_we;
  logic [3:0]  dmem_be;
  logic [31:0] dmem_wdata;
  logic        dmem_ack;
  logic [31:0] dmem_rdata;

  //--------------------------------------------------------------------------
  // Memory models
  //--------------------------------------------------------------------------
  logic [31:0] instr_mem [0:4095];  // 16 KB instruction memory
  logic [31:0] data_mem  [0:4095];  // 16 KB data memory

  // Initialize from hex file
  initial begin
    $readmemh("programs/simple_add.hex", instr_mem);
  end

  // Instruction memory read (single cycle)
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      imem_ack <= 1'b0;
      imem_rdata <= '0;
    end else if (imem_req) begin
      imem_ack    <= 1'b1;
      imem_rdata  <= instr_mem[imem_addr[13:2]];
    end else begin
      imem_ack <= 1'b0;
    end
  end

  // Data memory (byte-addressable)
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      dmem_ack <= 1'b0;
      dmem_rdata <= '0;
    end else if (dmem_req) begin
      dmem_ack <= 1'b1;
      if (dmem_we) begin
        if (dmem_be[0]) data_mem[dmem_addr[13:2]][7:0]   <= dmem_wdata[7:0];
        if (dmem_be[1]) data_mem[dmem_addr[13:2]][15:8]  <= dmem_wdata[15:8];
        if (dmem_be[2]) data_mem[dmem_addr[13:2]][23:16] <= dmem_wdata[23:16];
        if (dmem_be[3]) data_mem[dmem_addr[13:2]][31:24] <= dmem_wdata[31:24];
      end
      dmem_rdata <= data_mem[dmem_addr[13:2]];
    end else begin
      dmem_ack <= 1'b0;
    end
  end

  //--------------------------------------------------------------------------
  // DUT instantiation
  //--------------------------------------------------------------------------
  tpt_core dut (
      .clk_i         (clk),
      .rst_n_i       (rst_n),

      .imem_addr_o   (imem_addr),
      .imem_rdata_i  (imem_rdata),
      .imem_req_o    (imem_req),
      .imem_ack_i    (imem_ack),

      .dmem_addr_o   (dmem_addr),
      .dmem_req_o    (dmem_req),
      .dmem_we_o     (dmem_we),
      .dmem_be_o     (dmem_be),
      .dmem_wdata_o  (dmem_wdata),
      .dmem_ack_i    (dmem_ack),
      .dmem_rdata_i  (dmem_rdata)
  );

  //--------------------------------------------------------------------------
  // Test stimulus and monitoring
  //--------------------------------------------------------------------------
  int cycle_count;
  int fail_count;

  // Compare one observed value with its expected value; log and count mismatches.
  task automatic check_val(input string name,
                           input logic [31:0] got,
                           input logic [31:0] want);
    if (got !== want) begin
      fail_count++;
      $display("  MISMATCH %-14s expected %0d (0x%0h), got %0d (0x%0h)",
               name, want, want, got, got);
    end
  endtask

  initial begin
    // Dump waveforms
    $dumpfile("tpt_sim.vcd");
    $dumpvars(0, tpt_tb);

    // Initialize
    clk   = 0;
    rst_n = 0;
    cycle_count = 0;

    // Load data memory with test data
    for (int i = 0; i < 16; i++) begin
      data_mem[i] = 32'(i * 10);  // [0, 10, 20, ..., 150]
    end

    // Reset pulse
    #20 rst_n = 1;

    // Run simulation
    #5000;

    // Display final state
    $display("========================================");
    $display("TPT Core Simulation Results");
    $display("Cycles: %0d", cycle_count);
    $display("========================================");

    // Check data memory results
    for (int i = 0; i < 8; i++) begin
      $display("  data_mem[%0d] = 0x%08h (%0d)", i, data_mem[i], data_mem[i]);
    end

    $display("========================================");

    // Verify results. Expected values are the arithmetic results of
    // programs/simple_add.asm (not the comments in it, one of which is wrong:
    // 10 << 20 is 0x00A00000).
    fail_count = 0;

    // Test 1: integer ALU and loads
    check_val("R1",  dut.regfile_inst.regs[1],  32'd0);     // LW from mem[0]
    check_val("R2",  dut.regfile_inst.regs[2],  32'd10);    // LW from mem[1]
    check_val("R3",  dut.regfile_inst.regs[3],  32'd20);    // LW from mem[2]
    check_val("R4",  dut.regfile_inst.regs[4],  32'd30);    // LW from mem[3]
    check_val("R5",  dut.regfile_inst.regs[5],  32'd30);    // R2 + R3
    check_val("R6",  dut.regfile_inst.regs[6],  32'd60);    // R4 + R5
    check_val("R7",  dut.regfile_inst.regs[7],  32'd70);    // R6 + R2
    check_val("R8",  dut.regfile_inst.regs[8],  32'd100);   // (R7 + R3) + R2
    check_val("R9",  dut.regfile_inst.regs[9],  32'd130);   // R8 + R4
    check_val("R10", dut.regfile_inst.regs[10], 32'd120);   // R9 - R2

    // Test 2: bitwise and shift
    check_val("R11", dut.regfile_inst.regs[11], 32'd10);    // LW from mem[1]
    check_val("R12", dut.regfile_inst.regs[12], 32'd20);    // LW from mem[2]
    check_val("R13", dut.regfile_inst.regs[13], 32'd0);     // 10 & 20
    check_val("R14", dut.regfile_inst.regs[14], 32'd30);    // 10 | 20
    check_val("R15", dut.regfile_inst.regs[15], 32'd30);    // 10 ^ 20
    check_val("R16", dut.regfile_inst.regs[16], 32'h00A0_0000); // 10 << 20
    check_val("R17", dut.regfile_inst.regs[17], 32'd10);    // R16 >> 20

    // Test 3: immediates
    check_val("R18", dut.regfile_inst.regs[18], 32'd42);    // 0 + 42
    check_val("R19", dut.regfile_inst.regs[19], 32'd50);    // R18 + 8
    check_val("R20", dut.regfile_inst.regs[20], 32'd30);    // R19 - 20

    // Test 4: multiply
    check_val("R21", dut.regfile_inst.regs[21], 32'd200);   // 10 * 20

    // Stores from the program (base R0 + offset)
    check_val("data_mem[4]", data_mem[4], 32'd120);         // R10
    check_val("data_mem[5]", data_mem[5], 32'd100);         // R8
    check_val("data_mem[6]", data_mem[6], 32'd200);         // R21

    $display("========================================");
    if (fail_count == 0) begin
      $display("PASS: All checks passed.");
      $display("========================================");
      $finish;
    end else begin
      $display("FAIL: %0d check(s) mismatched.", fail_count);
      $display("========================================");
      // $fatal exits with a nonzero status, so make/CI report the failure.
      $fatal(1, "tpt_tb: %0d check(s) mismatched", fail_count);
    end
  end

  // Cycle counter
  always @(posedge clk) begin
    if (rst_n) cycle_count <= cycle_count + 1;
  end

  // Watchdog timer
  initial begin
    #10000;
    $fatal(1, "tpt_tb: simulation timeout reached");
  end

endmodule : tpt_tb
