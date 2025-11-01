#!/usr/bin/env python3
"""
gem5 GPU-Style Parallel Processor Configuration
This configuration sets up multi-core parallel simulation for GPU-style analysis.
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

class ParallelProcessor(DerivO3CPU):
    """
    Simplified processor optimized for parallel throughput
    Simulates GPU-style simple cores
    """
    
    # Simplified pipeline for throughput optimization
    fetchWidth = 4
    decodeWidth = 4
    renameWidth = 4
    dispatchWidth = 4
    issueWidth = 4
    wbWidth = 4
    commitWidth = 4
    
    # Minimal pipeline delays
    fetchToDecodeDelay = 1
    decodeToRenameDelay = 1
    renameToIEWDelay = 1
    issueToExecuteDelay = 1
    commitToIEWDelay = 1
    commitToRenameDelay = 1
    commitToFetchDelay = 1
    
    # Simple functional units for parallel processing
    fuPool = FUPool(FUList=[
        # Basic ALUs
        IntALU(opLat=1, pipelined=True, count=2),
        IntMultDiv(opLat=4, pipelined=True, count=1),
        
        # Basic floating point
        FP_ALU(opLat=2, pipelined=True, count=2),
        FP_MultDiv(opLat=6, pipelined=True, count=1),
        
        # Memory units
        ReadPort(opLat=1, pipelined=True, count=1),
        WritePort(opLat=1, pipelined=True, count=1),
        RdWrPort(opLat=1, pipelined=True, count=2)
    ])
    
    # Simple branch predictor
    branchPred = BiModeBP(
        globalPredictorSize=1024,
        globalCtrBits=2,
        choicePredictorSize=1024,
        choiceCtrBits=2,
        BTBEntries=512,
        BTBTagSize=16,
        RASSize=16,
        instShiftAmt=2
    )

def build_parallel_system(options):
    """Build multi-core system for GPU-style parallel processing"""
    
    system = System()
    
    # Memory configuration for parallel system
    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange('1GB')]
    
    # Create multiple cores for parallel processing
    system.cpu = [ParallelProcessor() for i in range(options.num_cores)]
    
    # Private L1 caches for each core
    for i in range(options.num_cores):
        system.cpu[i].icache = L1ICache(size='16kB', assoc=2)
        system.cpu[i].dcache = L1DCache(size='16kB', assoc=2)
        system.cpu[i].icache.cpu_side = system.cpu[i].icache_port
        system.cpu[i].dcache.cpu_side = system.cpu[i].dcache_port
    
    # Shared L2 cache
    system.l2cache = L2Cache(size='2MB', assoc=8)
    
    # L2 bus for connecting L1 caches
    system.l2bus = L2XBar()
    
    # Connect L1 caches to L2 bus
    for i in range(options.num_cores):
        system.cpu[i].icache.mem_side = system.l2bus.slave
        system.cpu[i].dcache.mem_side = system.l2bus.slave
    
    # Connect L2 cache to L2 bus
    system.l2cache.cpu_side = system.l2bus.master
    
    # Memory bus
    system.membus = SystemXBar()
    system.l2cache.mem_side = system.membus.slave
    
    # Interrupt controllers for each core
    for i in range(options.num_cores):
        system.cpu[i].createInterruptController()
        system.cpu[i].interrupts[0].pio = system.membus.master
        system.cpu[i].interrupts[0].int_master = system.membus.slave
        system.cpu[i].interrupts[0].int_slave = system.cpu[i].interrupts[0].int_master
    
    # High-bandwidth memory controller for parallel workloads
    system.mem_ctrl = DDR4_2400_16x4()
    system.mem_ctrl.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.master
    
    # System port
    system.system_port = system.membus.slave
    
    # Clock domain
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = '1.5GHz'  # Lower frequency for many cores
    system.clk_domain.voltage_domain = VoltageDomain()
    
    # Set clock domain for all cores
    for i in range(options.num_cores):
        system.cpu[i].clk_domain = system.clk_domain
    
    return system

def get_processes(options):
    """Set up processes for parallel simulation"""
    multiprocesses = []
    
    # Create one process per core
    for i in range(options.num_cores):
        process = Process(pid=100 + i)
        process.executable = options.cmd
        process.cwd = os.getcwd()
        
        if options.options:
            process.cmd = [options.cmd] + options.options.split()
        else:
            process.cmd = [options.cmd]
            
        if options.input:
            process.input = options.input
        if options.output:
            process.output = f"{options.output}.{i}" if options.output else ""
            
        multiprocesses.append(process)
    
    return multiprocesses, options.num_cores

def main():
    """Main parallel simulation function"""
    parser = argparse.ArgumentParser(description='gem5 Parallel Processing Simulation')
    parser.add_argument("--cmd", required=True, help="Command to run")
    parser.add_argument("--options", default="", help="Command options")
    parser.add_argument("--input", default="", help="Input file")
    parser.add_argument("--output", default="", help="Output file prefix")
    parser.add_argument("--num-cores", type=int, default=8, help="Number of cores")
    parser.add_argument("--maxinsts", type=int, default=0, help="Maximum instructions")
    
    options = parser.parse_args()
    
    # Build system
    system = build_parallel_system(options)
    
    # Set up processes
    multiprocesses, numThreads = get_processes(options)
    
    # Assign processes to cores
    for i in range(options.num_cores):
        if i < len(multiprocesses):
            system.cpu[i].workload = multiprocesses[i]
    
    # Set up simulation
    root = Root(full_system=False, system=system)
    Simulation.run(options, root, system, FutureClass=None)

if __name__ == "__main__":
    main()