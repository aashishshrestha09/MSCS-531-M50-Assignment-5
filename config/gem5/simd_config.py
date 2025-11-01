#!/usr/bin/env python3
"""
gem5 SIMD Processor Configuration
This configuration script sets up gem5 simulation for ARM NEON SIMD analysis.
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

class ARMNEONProcessor(DerivO3CPU):
    """
    ARM Cortex-A78 with NEON SIMD Configuration
    Optimized for SIMD instruction analysis
    """
    
    # SIMD-optimized pipeline configuration
    fetchWidth = 6
    decodeWidth = 6
    renameWidth = 6
    dispatchWidth = 6
    issueWidth = 6
    wbWidth = 6
    commitWidth = 6
    
    # Pipeline delays optimized for SIMD workloads
    fetchToDecodeDelay = 1
    decodeToRenameDelay = 1
    renameToIEWDelay = 1
    issueToExecuteDelay = 1
    commitToIEWDelay = 1
    commitToRenameDelay = 1
    commitToFetchDelay = 1
    
    # Enhanced functional units for NEON SIMD
    fuPool = FUPool(FUList=[
        # Standard integer units
        IntALU(opLat=1, pipelined=True, count=3),
        IntMultDiv(opLat=3, pipelined=True, count=1),
        
        # Enhanced floating point for SIMD
        FP_ALU(opLat=2, pipelined=True, count=2),
        FP_MultDiv(opLat=4, pipelined=True, count=1),
        
        # NEON SIMD units
        SIMD_Unit(opLat=1, pipelined=True, count=2),
        
        # Memory system optimized for vector loads/stores
        ReadPort(opLat=1, pipelined=True, count=2),
        WritePort(opLat=1, pipelined=True, count=2),
        RdWrPort(opLat=1, pipelined=True, count=2)
    ])
    
    # Advanced branch predictor
    branchPred = BiModeBP(
        globalPredictorSize=4096,
        globalCtrBits=2,
        choicePredictorSize=4096,
        choiceCtrBits=2,
        BTBEntries=2048,
        BTBTagSize=16,
        RASSize=32,
        instShiftAmt=2
    )
    
    # Load/Store queue sizes for SIMD operations
    LQEntries = 64
    SQEntries = 64

def build_simd_system(options):
    """Build gem5 system for SIMD analysis"""
    
    system = System()
    
    # Memory configuration
    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange('256MB')]
    
    # Create ARM NEON processor
    system.cpu = ARMNEONProcessor()
    
    # Cache configuration optimized for SIMD workloads
    system.cpu.icache = L1ICache(size='32kB', assoc=4)
    system.cpu.dcache = L1DCache(size='64kB', assoc=8)  # Larger associativity for SIMD
    system.cpu.icache.cpu_side = system.cpu.icache_port
    system.cpu.dcache.cpu_side = system.cpu.dcache_port
    
    # Shared L2 cache
    system.l2cache = L2Cache(size='512kB', assoc=8)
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
    
    # Memory controller (ARM typical)
    system.mem_ctrl = DDR4_2400_8x8()
    system.mem_ctrl.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.master
    
    # System port
    system.system_port = system.membus.slave
    
    # Clock domain
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = '2.4GHz'  # Typical ARM frequency
    system.clk_domain.voltage_domain = VoltageDomain()
    
    system.cpu.clk_domain = system.clk_domain
    
    return system

def get_processes(options):
    """Set up the process to simulate"""
    multiprocesses = []
    
    process = Process(pid=100)
    process.executable = options.cmd
    process.cwd = os.getcwd()
    
    if options.options:
        process.cmd = [options.cmd] + options.options.split()
    else:
        process.cmd = [options.cmd]
        
    if options.input:
        process.input = options.input
    if options.output:
        process.output = options.output
        
    multiprocesses.append(process)
    
    return multiprocesses, 1

def main():
    """Main SIMD simulation function"""
    parser = argparse.ArgumentParser(description='gem5 ARM NEON SIMD Simulation')
    parser.add_argument("--cmd", required=True, help="Command to run")
    parser.add_argument("--options", default="", help="Command options")
    parser.add_argument("--input", default="", help="Input file")
    parser.add_argument("--output", default="", help="Output file")
    parser.add_argument("--maxinsts", type=int, default=0, help="Maximum instructions")
    
    options = parser.parse_args()
    
    # Build system
    system = build_simd_system(options)
    
    # Set up process
    multiprocesses, numThreads = get_processes(options)
    system.cpu.workload = multiprocesses[0]
    
    # Set up simulation
    root = Root(full_system=False, system=system)
    Simulation.run(options, root, system, FutureClass=None)

if __name__ == "__main__":
    main()