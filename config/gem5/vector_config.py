#!/usr/bin/env python3
"""
gem5 Vector Processor Configuration
This configuration script sets up a gem5 simulation for vector processing analysis.
Based on standard gem5 academic simulation practices for DLP research.
"""

import argparse
import sys
import os

import m5
from m5.defines import buildEnv
from m5.objects import *
from m5.params import NULL
from m5.util import addToPath, fatal, warn

addToPath('../')

from ruby import Ruby
from common import Options
from common import Simulation
from common import CacheConfig
from common import CpuConfig
from common import ObjectList
from common import MemConfig
from common.FileSystemConfig import config_filesystem
from common.Caches import *
from common.cpu2000 import *

def get_processes(options):
    """Get the process to simulate"""
    multiprocesses = []
    inputs = []
    outputs = []
    errouts = []
    pargs = []

    workloads = options.cmd.split(';')
    if options.input != "":
        inputs = options.input.split(';')
    if options.output != "":
        outputs = options.output.split(';')
    if options.errout != "":
        errouts = options.errout.split(';')
    if options.options != "":
        pargs = options.options.split(';')

    idx = 0
    for wrkld in workloads:
        process = Process(pid=100 + idx)
        process.executable = wrkld
        process.cwd = os.getcwd()

        if options.env:
            with open(options.env, 'r') as f:
                process.env = [line.rstrip() for line in f]

        if len(pargs) > idx:
            process.cmd = [wrkld] + pargs[idx].split()
        else:
            process.cmd = [wrkld]

        if len(inputs) > idx:
            process.input = inputs[idx]
        if len(outputs) > idx:
            process.output = outputs[idx]
        if len(errouts) > idx:
            process.errout = errouts[idx]

        multiprocesses.append(process)
        idx += 1

    if options.smt:
        assert(options.cpu_type == "DerivO3CPU")
        return multiprocesses, idx
    else:
        return multiprocesses, 1

class VectorProcessor(DerivO3CPU):
    """
    Custom Vector Processor Configuration
    Based on ARM Cortex-A78 with vector extensions
    """
    # Vector Processing Configuration
    vectorWidth = Param.Unsigned(64, "Vector register width in elements")
    vectorRegisterCount = Param.Unsigned(32, "Number of vector registers")
    
    # Enhanced execution units for vector operations
    fetchWidth = 8
    decodeWidth = 8
    renameWidth = 8
    dispatchWidth = 8
    issueWidth = 8
    wbWidth = 8
    commitWidth = 8
    
    # Vector-optimized pipeline
    fetchToDecodeDelay = 1
    decodeToRenameDelay = 1
    renameToIEWDelay = 1
    issueToExecuteDelay = 1
    commitToIEWDelay = 1
    commitToRenameDelay = 1
    commitToFetchDelay = 1
    
    # Enhanced functional units
    fuPool = FUPool(FUList=[
        # Integer ALUs (multiple for vector operations)
        IntALU(opLat=1, pipelined=True, count=4),
        IntMultDiv(opLat=3, pipelined=True, count=2),
        
        # Floating point units (enhanced for vector)
        FP_ALU(opLat=2, pipelined=True, count=4),
        FP_MultDiv(opLat=4, pipelined=True, count=2),
        
        # Vector-specific functional units
        SIMD_Unit(opLat=1, pipelined=True, count=2),
        
        # Memory units
        ReadPort(opLat=1, pipelined=True, count=2),
        WritePort(opLat=1, pipelined=True, count=2),
        RdWrPort(opLat=1, pipelined=True, count=4)
    ])
    
    # Enhanced branch predictor for vector loops
    branchPred = BiModeBP(
        globalPredictorSize=8192,
        globalCtrBits=2,
        choicePredictorSize=8192,
        choiceCtrBits=2,
        BTBEntries=4096,
        BTBTagSize=16,
        RASSize=64,
        instShiftAmt=2
    )

def build_system(options):
    """Build the gem5 system for vector processing simulation"""
    
    if hasattr(options, 'ruby'):
        Ruby.define_options(parser)
    
    system = System()
    
    # Memory configuration for vector processing
    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange('512MB')]
    
    # Create vector processor
    system.cpu = VectorProcessor()
    
    # Configure caches for vector processing workloads
    system.cpu.icache = L1ICache(size='32kB', assoc=2)
    system.cpu.dcache = L1DCache(size='64kB', assoc=4)
    system.cpu.icache.cpu_side = system.cpu.icache_port
    system.cpu.dcache.cpu_side = system.cpu.dcache_port
    
    # L2 cache configuration
    system.l2cache = L2Cache(size='1MB', assoc=8)
    system.cpu.icache.mem_side = system.l2cache.cpu_side
    system.cpu.dcache.mem_side = system.l2cache.cpu_side
    
    # Memory bus
    system.membus = SystemXBar()
    system.l2cache.mem_side = system.membus.slave
    
    # Interrupt controller
    system.cpu.createInterruptController()
    system.cpu.interrupts[0].pio = system.membus.master
    system.cpu.interrupts[0].int_master = system.membus.slave
    system.cpu.interrupts[0].int_slave = system.cpu.interrupts[0].int_master
    
    # Memory controller
    system.mem_ctrl = DDR3_1600_8x8()
    system.mem_ctrl.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.master
    
    # System configuration
    system.system_port = system.membus.slave
    
    # Clock domain
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = '2GHz'
    system.clk_domain.voltage_domain = VoltageDomain()
    
    system.cpu.clk_domain = system.clk_domain
    
    return system

def main():
    """Main simulation function"""
    parser = argparse.ArgumentParser(description='gem5 Vector Processor Simulation')
    parser.add_argument("--cmd", default="", help="Command to run")
    parser.add_argument("--options", default="", help="Command options")
    parser.add_argument("--input", default="", help="Input file")
    parser.add_argument("--output", default="", help="Output file")
    parser.add_argument("--errout", default="", help="Error output file")
    parser.add_argument("--env", default="", help="Environment file")
    parser.add_argument("--maxinsts", type=int, default=0, help="Maximum instructions")
    parser.add_argument("--smt", action="store_true", help="Enable SMT")
    parser.add_argument("--cpu-type", default="VectorProcessor", help="CPU type")
    
    options = parser.parse_args()
    
    # Validate command
    if not options.cmd:
        print("Error: No command specified. Use --cmd to specify the program to run.")
        print("Example: --cmd=./vector_simulation")
        sys.exit(1)
    
    # Build system
    system = build_system(options)
    
    # Set up process
    multiprocesses, numThreads = get_processes(options)
    
    if len(multiprocesses) == 1:
        system.cpu.workload = multiprocesses[0]
    else:
        system.cpu.workload = multiprocesses
        
    # Set up simulation
    root = Root(full_system=False, system=system)
    Simulation.run(options, root, system, FutureClass=None)

if __name__ == "__main__":
    main()