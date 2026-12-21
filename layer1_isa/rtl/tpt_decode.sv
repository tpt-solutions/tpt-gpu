//==============================================================================
// tpt_decode.sv — TPT Instruction Decoder
//==============================================================================
// TPT GPU — Tensor Processing Technology
// License: Apache License 2.0 (with Express Patent Grant)
//
// Decodes a 32-bit instruction word into the decoded_instr_t struct.
// Determines instruction format type, opcode, register addresses,
// immediates, and control flags.
//==============================================================================

module tpt_decode (
    input  logic [31:0]           instr_i,
    output tpt_pkg::decoded_instr_t decoded_o
);

  import tpt_pkg::*;

  //--------------------------------------------------------------------------
  // Field extraction
  //--------------------------------------------------------------------------
  logic [4:0]  opcode_field;
  logic [4:0]  rd_field;
  logic [4:0]  rs1_field;
  logic [4:0]  rs2_field;
  logic [4:0]  func_field;     // R-type function field (bits 11:7)
  logic [4:0]  func_i_field;   // I-, M- and J-type function field (bits 4:0)
  logic [4:0]  br_func_field;  // B-type function field (bits 16:12)
  logic [4:0]  subop_field;
  logic [11:0] imm_field;
  logic [21:0] jump_field;
  logic [1:0]  vsz_field;
  logic [1:0]  vdm_field;

  assign opcode_field = instr_i[OPCODE_MSB:OPCODE_LSB];
  assign rd_field     = instr_i[RD_MSB:RD_LSB];
  assign rs1_field    = instr_i[RS1_MSB:RS1_LSB];
  assign rs2_field    = instr_i[RS2_MSB:RS2_LSB];
  // Function field position depends on the format (see layer1_isa/spec/tpt_isa_spec.md, section 2):
  //   R-type: bits 11:7.  I-type, M-type, J-type: bits 4:0.  B-type: bits 16:12.
  // Bits 6:0 of an R-type word are reserved and zero, which is what lets
  // the I-type ALU form be told apart from the R-type form (see OP_ALU_INT).
  assign func_field   = instr_i[FUNC_MSB:FUNC_LSB];
  assign func_i_field = instr_i[4:0];
  assign br_func_field = instr_i[16:12];
  assign subop_field  = instr_i[VSUBOP_MSB:VSUBOP_LSB];
  assign imm_field    = instr_i[IMM_I_MSB:IMM_I_LSB];
  assign jump_field   = instr_i[JMP_TGT_MSB:JMP_TGT_LSB];
  assign vsz_field    = instr_i[VSZ_MSB:VSZ_LSB];
  assign vdm_field    = instr_i[VDM_MSB:VDM_LSB];

  //--------------------------------------------------------------------------
  // Main decode logic
  //--------------------------------------------------------------------------
  always_comb begin
    decoded_o                   = '0;
    decoded_o.valid             = 1'b0;
    decoded_o.opcode            = opcode_t'(opcode_field);
    decoded_o.is_r_type         = 1'b0;
    decoded_o.is_i_type         = 1'b0;
    decoded_o.is_m_type         = 1'b0;
    decoded_o.is_b_type         = 1'b0;
    decoded_o.is_j_type         = 1'b0;
    decoded_o.is_v_type         = 1'b0;

    unique case (opcode_t'(opcode_field))

      OP_ALU_INT: begin
        decoded_o.valid  = 1'b1;
        decoded_o.is_alu = 1'b1;
        decoded_o.rd     = rd_field;
        decoded_o.rs1    = rs1_field;
        if ((func_i_field == FUNC_ADDI) || (func_i_field == FUNC_SUBI)) begin
          // I-type: immediate form, function in bits 4:0, imm in bits 16:5
          decoded_o.is_i_type = 1'b1;
          decoded_o.func      = func_i_field;
          decoded_o.imm       = imm_field;
        end else begin
          // R-type: register form, function in bits 11:7
          decoded_o.is_r_type = 1'b1;
          decoded_o.rs2       = rs2_field;
          decoded_o.func      = func_field;
        end
      end

      OP_ALU_FP: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_r_type = 1'b1;
        decoded_o.is_alu    = 1'b1;
        decoded_o.is_fp     = 1'b1;
        decoded_o.rd        = rd_field;
        decoded_o.rs1       = rs1_field;
        decoded_o.rs2       = rs2_field;
        decoded_o.func      = func_field;
      end

      OP_ALU_COMP, OP_ALU_LOG: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_r_type = 1'b1;
        decoded_o.is_alu    = 1'b1;
        decoded_o.rd        = rd_field;
        decoded_o.rs1       = rs1_field;
        decoded_o.rs2       = rs2_field;
        decoded_o.func      = func_field;
      end

      OP_MEM_LD: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_m_type = 1'b1;
        decoded_o.is_load   = 1'b1;
        decoded_o.rd        = rd_field;
        decoded_o.rs1       = rs1_field;
        decoded_o.func      = func_i_field;
        decoded_o.imm       = imm_field;
      end

      OP_MEM_ST: begin
        // M-type store: rs1 = base address register, rd field = store data
        // register (the spec's "rd" slot, reused for data since M-type has no rs2).
        // Data is read via rs2 so the store-data forwarding/hazard path applies.
        decoded_o.valid     = 1'b1;
        decoded_o.is_m_type = 1'b1;
        decoded_o.is_store  = 1'b1;
        decoded_o.rd        = 5'd0;
        decoded_o.rs1       = rs1_field;
        decoded_o.rs2       = rd_field;
        decoded_o.func      = func_i_field;
        decoded_o.imm       = imm_field;
      end

      OP_MEM_ATOM: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_m_type = 1'b1;
        decoded_o.is_store  = 1'b1;
        decoded_o.rd        = rd_field;
        decoded_o.rs1       = rs1_field;
        decoded_o.rs2       = rs2_field;
        decoded_o.func      = func_i_field;
        decoded_o.imm       = imm_field;
      end

      OP_CTRL_BR: begin
        // B-type: rs1 bits 26:22 (decoder's rd field), rs2 bits 21:17
        // (decoder's rs1 field), function bits 16:12, offset bits 11:0.
        decoded_o.valid     = 1'b1;
        decoded_o.is_b_type = 1'b1;
        decoded_o.is_branch = 1'b1;
        decoded_o.rs1       = rd_field;
        decoded_o.rs2       = rs1_field;
        decoded_o.func      = br_func_field;
        decoded_o.imm       = instr_i[11:0];
      end

      OP_CTRL_J: begin
        // J-type has no register operands in the spec: function in bits 4:0,
        // target in bits 26:5.
        decoded_o.valid      = 1'b1;
        decoded_o.is_j_type  = 1'b1;
        decoded_o.is_jump    = 1'b1;
        decoded_o.jump_target = jump_field;
        decoded_o.func       = func_i_field;
      end

      OP_CTRL_SYNC: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_r_type = 1'b1;
        decoded_o.func      = func_field;
      end

      OP_VEC: begin
        decoded_o.valid      = 1'b1;
        decoded_o.is_v_type  = 1'b1;
        decoded_o.is_vector  = 1'b1;
        decoded_o.rd         = rd_field;
        decoded_o.rs1        = rs1_field;
        decoded_o.rs2        = rs2_field;
        decoded_o.func       = func_field;
        decoded_o.subop      = subop_field;
        decoded_o.vec_size   = vsz_field;
        decoded_o.vec_dest_mod = vdm_field;
      end

      OP_TENSOR: begin
        decoded_o.valid      = 1'b1;
        decoded_o.is_v_type  = 1'b1;
        decoded_o.is_tensor  = 1'b1;
        decoded_o.rd         = rd_field;
        decoded_o.rs1        = rs1_field;
        decoded_o.rs2        = rs2_field;
        decoded_o.func       = func_field;
        decoded_o.subop      = subop_field;
        decoded_o.vec_size   = vsz_field;
      end

      OP_SYSTEM: begin
        decoded_o.valid     = 1'b1;
        decoded_o.is_r_type = 1'b1;
        decoded_o.rd        = rd_field;
        decoded_o.rs1       = rs1_field;
        decoded_o.func      = func_field;
        decoded_o.imm       = imm_field;
      end

      OP_PRED: begin
        decoded_o.valid         = 1'b1;
        decoded_o.is_r_type     = 1'b1;
        decoded_o.uses_predicate = 1'b1;
        decoded_o.rd             = rd_field;
        decoded_o.rs1            = rs1_field;
        decoded_o.rs2            = rs2_field;
        decoded_o.func           = func_field;
      end

      default: begin
        decoded_o.valid = 1'b0;
      end
    endcase
  end

endmodule : tpt_decode
