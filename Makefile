# Compiler and flags
CC = gcc
CFLAGS = -O2 -Wall -Wextra -std=c99 -march=native
LDFLAGS = -lm -lpthread

# Directories
SRC_DIR = src
BUILD_DIR = build
RESULTS_DIR = results
SCRIPTS_DIR = scripts
CONFIG_DIR = config

# Source subdirectories
VECTOR_SRC = $(SRC_DIR)/vector
SIMD_SRC = $(SRC_DIR)/simd
GPU_SRC = $(SRC_DIR)/gpu

# Executables
VECTOR_TARGET = $(BUILD_DIR)/vector_simulation
SIMD_TARGET = $(BUILD_DIR)/simd_demonstration
GPU_TARGET = $(BUILD_DIR)/gpu_simulation

# Source files
VECTOR_SOURCES = $(wildcard $(VECTOR_SRC)/*.c)
SIMD_SOURCES = $(wildcard $(SIMD_SRC)/*.c)
GPU_SOURCES = $(wildcard $(GPU_SRC)/*.c)

# Object files
VECTOR_OBJECTS = $(VECTOR_SOURCES:$(VECTOR_SRC)/%.c=$(BUILD_DIR)/%.o)
SIMD_OBJECTS = $(SIMD_SOURCES:$(SIMD_SRC)/%.c=$(BUILD_DIR)/%.o)
GPU_OBJECTS = $(GPU_SOURCES:$(GPU_SRC)/%.c=$(BUILD_DIR)/%.o)

# Default target
.PHONY: all
all: setup $(VECTOR_TARGET) $(SIMD_TARGET) $(GPU_TARGET)

# Setup build directory
.PHONY: setup
setup:
	@mkdir -p $(BUILD_DIR)
	@mkdir -p $(RESULTS_DIR)/figures
	@mkdir -p $(RESULTS_DIR)/gem5-outputs

# Vector processing executable
$(VECTOR_TARGET): $(VECTOR_OBJECTS)
	@echo "Linking vector simulation..."
	$(CC) $(VECTOR_OBJECTS) -o $@ $(LDFLAGS)

# SIMD processing executable
$(SIMD_TARGET): $(SIMD_OBJECTS)
	@echo "Linking SIMD demonstration..."
	$(CC) $(SIMD_OBJECTS) -o $@ $(LDFLAGS)

# GPU simulation executable
$(GPU_TARGET): $(GPU_OBJECTS)
	@echo "Linking GPU simulation..."
	$(CC) $(GPU_OBJECTS) -o $@ $(LDFLAGS)

# Vector object files
$(BUILD_DIR)/%.o: $(VECTOR_SRC)/%.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) -c $< -o $@

# SIMD object files  
$(BUILD_DIR)/%.o: $(SIMD_SRC)/%.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) -c $< -o $@

# GPU object files
$(BUILD_DIR)/%.o: $(GPU_SRC)/%.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) -c $< -o $@

# Run all simulations
.PHONY: run
run: all
	@echo "Running DLP simulations..."
	@echo "1. Vector Processing Simulation:"
	./$(VECTOR_TARGET)
	@echo "\n2. SIMD Demonstration:"
	./$(SIMD_TARGET)
	@echo "\n3. GPU-Style Parallel Simulation:"
	./$(GPU_TARGET)

# Generate analysis plots
.PHONY: plots
plots:
	@echo "Generating analysis plots..."
	python3 $(SCRIPTS_DIR)/analysis/generate_figures.py
	python3 $(SCRIPTS_DIR)/analysis/generate_gem5_plots.py

# Run gem5 simulations
.PHONY: gem5
gem5:
	@echo "Running gem5 analysis..."
	@echo "gem5 analysis requires full gem5 installation and configuration"

# Complete workflow  
.PHONY: demo
demo: all plots
	@echo "Running complete DLP analysis workflow..."
	@echo "Complete analysis workflow available"

# Clean build artifacts
.PHONY: clean
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(BUILD_DIR)/*

# Clean everything including results
.PHONY: clean-all
clean-all:
	@echo "Cleaning all build artifacts and results..."
	rm -rf $(BUILD_DIR)/*
	rm -f $(RESULTS_DIR)/figures/*.png
	rm -f $(RESULTS_DIR)/gem5-outputs/*.txt

# Install Python dependencies
.PHONY: install-deps
install-deps:
	@echo "Installing Python dependencies..."
	pip3 install -r requirements.txt

# Project information
.PHONY: info
info:
	@echo "DLP Analysis Project Structure:"
	@echo "================================"
	@echo "src/          - Source code organized by DLP type"
	@echo "  vector/     - Vector processing implementations"
	@echo "  simd/       - SIMD instruction demonstrations"
	@echo "  gpu/        - GPU-style parallel processing"
	@echo "config/       - Configuration files"
	@echo "  gem5/       - gem5 analysis configurations"
	@echo "scripts/      - Analysis scripts"
	@echo "  analysis/   - Python plotting and analysis"
	@echo "results/      - Generated figures and analysis outputs"
	@echo "build/        - Compiled executables and objects"
	@echo ""
	@echo "Key Targets:"
	@echo "  make all    - Build all executables"
	@echo "  make run    - Execute all implementations"
	@echo "  make plots  - Generate analysis figures"
	@echo "  make gem5   - Run gem5 analysis"
	@echo "  make demo   - Complete workflow"
	@echo "  make clean  - Clean build artifacts only"
	@echo "  make clean-all - Clean build artifacts and results"

# Help target
.PHONY: help
help: info
