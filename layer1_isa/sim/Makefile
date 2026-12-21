#==============================================================================
# Makefile — TPT ISA Simulation Build (Silicon-Ready)
#==============================================================================
# TPT GPU — Tensor Processing Technology
# License: Apache License 2.0 (with Express Patent Grant)
#==============================================================================
#
# Targets:
#   make sim       — Basic core simulation
#   make silicon   — Full silicon integration test (CSR, scheduler, caches)
#   make asm       — Assemble test programs
#   make clean     — Remove build artifacts
#==============================================================================

IVL = iverilog
VVP = vvp
VERILATOR = verilator
PY  = python3

# Verilator build dir. Must not contain spaces (GNU make refuses them), so it
# lives outside the repo by default. Override with: make sim VL_OBJ=/some/path
VL_OBJ = $(HOME)/.cache/tpt-gpu-verilator
GTKWAVE = gtkwave

RTL_DIR = ../rtl
SIM_DIR = .
PROG_DIR = programs

RTL_SRC = \
    $(RTL_DIR)/tpt_pkg.sv \
    $(RTL_DIR)/tpt_decode.sv \
    $(RTL_DIR)/tpt_regfile.sv \
    $(RTL_DIR)/tpt_vregfile.sv \
    $(RTL_DIR)/tpt_pregfile.sv \
    $(RTL_DIR)/tpt_sr_file.sv \
    $(RTL_DIR)/tpt_alu.sv \
    $(RTL_DIR)/tpt_lsu.sv \
    $(RTL_DIR)/tpt_ctrl.sv \
    $(RTL_DIR)/tpt_tensor_unit.sv \
    $(RTL_DIR)/tpt_pipeline.sv \
    $(RTL_DIR)/tpt_warp_sched.sv \
    $(RTL_DIR)/tpt_branch_pred.sv \
    $(RTL_DIR)/tpt_icache.sv \
    $(RTL_DIR)/tpt_dcache.sv \
    $(RTL_DIR)/tpt_mmu.sv \
    $(RTL_DIR)/tpt_csr.sv \
    $(RTL_DIR)/tpt_core.sv \
    $(RTL_DIR)/tpt_l2cache.sv \
    $(RTL_DIR)/tpt_mem_ctrl.sv \
    $(RTL_DIR)/tpt_gpu_top.sv

TB_SRC = $(SIM_DIR)/tpt_tb.sv
SILICON_TB = $(SIM_DIR)/tpt_silicon_tb.sv
VVP_OUT = tpt_sim.vvp
VCD_OUT = tpt_sim.vcd
SILICON_VVP = tpt_silicon_sim.vvp
FP32_TB = $(SIM_DIR)/tpt_fp32_tb.sv
FP32_VVP = tpt_fp32_sim.vvp
FP32_LOG = tpt_fp32_sim.log

all: sim

asm:
	$(PY) tpt_assemble.py $(PROG_DIR)/simple_add.asm

# Default simulator: Verilator (compiled to a native binary).
# FP32 math goes through tpt_pkg helpers (no SystemVerilog shortreal), so
# the -Wno-SHORTREAL flag below is no longer needed but harmless.
sim: asm
	mkdir -p $(VL_OBJ)
	$(VERILATOR) --binary --timing -sv -Wno-fatal -Wno-lint -Wno-style \
		-Wno-SHORTREAL -Wno-UNOPTFLAT --top-module tpt_tb \
		--Mdir $(VL_OBJ) -o tpt_sim_vl $(RTL_SRC) $(TB_SRC)
	$(VL_OBJ)/tpt_sim_vl

# Icarus Verilog alternative (also used by `make silicon`).
sim-iverilog: asm
	$(IVL) -g2012 -o $(VVP_OUT) $(RTL_SRC) $(TB_SRC)
	$(VVP) $(VVP_OUT)

silicon:
	$(IVL) -g2012 -DSIMULATION -o $(SILICON_VVP) $(RTL_SRC) $(SILICON_TB)
	$(VVP) $(SILICON_VVP)

# Unit test for the binary32 helpers in tpt_pkg. Fails if the run does not
# print "0 failed": iverilog 12's vvp exits 0 even after $fatal.
fp32-test:
	$(IVL) -g2012 -o $(FP32_VVP) $(RTL_DIR)/tpt_pkg.sv $(FP32_TB)
	$(VVP) $(FP32_VVP) | tee $(FP32_LOG)
	grep -q ' 0 failed' $(FP32_LOG)

wave: $(VCD_OUT)
	$(GTKWAVE) $(VCD_OUT)

clean:
	rm -f $(VVP_OUT) $(VCD_OUT) $(SILICON_VVP) $(FP32_VVP) $(FP32_LOG)
	rm -rf work/
