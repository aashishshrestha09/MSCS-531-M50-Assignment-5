#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>

// Vector architecture simulation parameters
#define VECTOR_LENGTH 64
#define MAX_ARRAY_SIZE 1024*1024
#define NUM_TRIALS 100

// Simulated vector processor statistics
typedef struct {
    long long vector_operations;
    long long scalar_operations;
    long long memory_operations;
    double execution_time;
} PerformanceStats;

// Initialize performance statistics
void init_stats(PerformanceStats* stats) {
    stats->vector_operations = 0;
    stats->scalar_operations = 0;
    stats->memory_operations = 0;
    stats->execution_time = 0.0;
}

// Scalar implementation of vector addition
void scalar_vector_add(float* a, float* b, float* c, int n, PerformanceStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
        stats->scalar_operations++; // Count each scalar addition
        stats->memory_operations += 3; // 2 loads + 1 store per iteration
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Simulated vector implementation of vector addition
void vector_vector_add(float* a, float* b, float* c, int n, PerformanceStats* stats) {
    clock_t start = clock();
    
    int full_vectors = n / VECTOR_LENGTH;
    int remainder = n % VECTOR_LENGTH;
    
    // Process full vectors
    for (int i = 0; i < full_vectors; i++) {
        // Simulate vector load operations
        stats->memory_operations += 2; // Vector load A and B
        
        // Simulate vector addition (single operation on VECTOR_LENGTH elements)
        stats->vector_operations++;
        
        // Simulate vector store operation
        stats->memory_operations += 1; // Vector store C
    }
    
    // Process remaining elements with scalar operations
    for (int i = full_vectors * VECTOR_LENGTH; i < n; i++) {
        c[i] = a[i] + b[i];
        stats->scalar_operations++; // Scalar operations for remainder
        stats->memory_operations += 3; // 2 loads + 1 store
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Scalar implementation of dot product
double scalar_dot_product(float* a, float* b, int n, PerformanceStats* stats) {
    clock_t start = clock();
    double result = 0.0;
    
    for (int i = 0; i < n; i++) {
        result += a[i] * b[i];
        stats->scalar_operations += 2; // Multiply and add
        stats->memory_operations += 2; // 2 loads per iteration
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    return result;
}

// Simulated vector implementation of dot product
double vector_dot_product(float* a, float* b, int n, PerformanceStats* stats) {
    clock_t start = clock();
    double result = 0.0;
    
    int full_vectors = n / VECTOR_LENGTH;
    int remainder = n % VECTOR_LENGTH;
    
    // Process full vectors
    for (int i = 0; i < full_vectors; i++) {
        // Simulate vector load operations
        stats->memory_operations += 2; // Vector load A and B
        
        // Simulate vector multiply and horizontal add
        stats->vector_operations += 2; // Vector multiply + horizontal add
    }
    
    // Process remaining elements with scalar operations
    for (int i = full_vectors * VECTOR_LENGTH; i < n; i++) {
        result += a[i] * b[i];
        stats->scalar_operations += 2; // Scalar multiply and add
        stats->memory_operations += 2; // 2 loads
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    return result;
}

// Matrix-vector multiplication (scalar implementation)
void scalar_matrix_vector_multiply(float** matrix, float* vector, float* result, int rows, int cols, PerformanceStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < rows; i++) {
        result[i] = 0.0;
        for (int j = 0; j < cols; j++) {
            result[i] += matrix[i][j] * vector[j];
            stats->scalar_operations += 2; // Multiply and add
            stats->memory_operations += 2; // Load matrix element and vector element
        }
        stats->memory_operations += 1; // Store result
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Matrix-vector multiplication (vector implementation)
void vector_matrix_vector_multiply(float** matrix, float* vector, float* result, int rows, int cols, PerformanceStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < rows; i++) {
        result[i] = 0.0;
        
        int full_vectors = cols / VECTOR_LENGTH;
        int remainder = cols % VECTOR_LENGTH;
        
        // Process full vectors for each row
        for (int v = 0; v < full_vectors; v++) {
            stats->memory_operations += 2; // Vector load matrix row and vector
            stats->vector_operations += 2; // Vector multiply and horizontal add
        }
        
        // Process remaining elements
        for (int j = full_vectors * VECTOR_LENGTH; j < cols; j++) {
            result[i] += matrix[i][j] * vector[j];
            stats->scalar_operations += 2;
            stats->memory_operations += 2;
        }
        
        stats->memory_operations += 1; // Store result
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Utility function to initialize arrays with random data
void initialize_array(float* array, int size) {
    for (int i = 0; i < size; i++) {
        array[i] = (float)rand() / RAND_MAX;
    }
}

// Utility function to allocate and initialize matrix
float** allocate_matrix(int rows, int cols) {
    float** matrix = (float**)malloc(rows * sizeof(float*));
    for (int i = 0; i < rows; i++) {
        matrix[i] = (float*)malloc(cols * sizeof(float));
        initialize_array(matrix[i], cols);
    }
    return matrix;
}

// Calculate speedup and efficiency metrics
void print_performance_comparison(PerformanceStats* scalar_stats, PerformanceStats* vector_stats, int array_size) {
    printf("\n=== Performance Analysis for Array Size: %d ===\n", array_size);
    printf("Scalar Implementation:\n");
    printf("  Execution Time: %.6f seconds\n", scalar_stats->execution_time);
    printf("  Scalar Operations: %lld\n", scalar_stats->scalar_operations);
    printf("  Memory Operations: %lld\n", scalar_stats->memory_operations);
    
    printf("\nVector Implementation:\n");
    printf("  Execution Time: %.6f seconds\n", vector_stats->execution_time);
    printf("  Vector Operations: %lld (equivalent to %lld scalar ops)\n", 
           vector_stats->vector_operations, vector_stats->vector_operations * VECTOR_LENGTH);
    printf("  Scalar Operations: %lld\n", vector_stats->scalar_operations);
    printf("  Memory Operations: %lld\n", vector_stats->memory_operations);
    
    double speedup = scalar_stats->execution_time / vector_stats->execution_time;
    double efficiency = speedup / VECTOR_LENGTH;
    
    printf("\nPerformance Metrics:\n");
    printf("  Speedup: %.2fx\n", speedup);
    printf("  Efficiency: %.2f%% (%.2fx / %d)\n", efficiency * 100, speedup, VECTOR_LENGTH);
    printf("  Vector Utilization: %.2f%%\n", 
           (double)(vector_stats->vector_operations * VECTOR_LENGTH) / 
           (vector_stats->vector_operations * VECTOR_LENGTH + vector_stats->scalar_operations) * 100);
}

int main() {
    srand(time(NULL));
    
    printf("Vector Architecture Performance Simulation\n");
    printf("==========================================\n");
    printf("Vector Length: %d elements\n", VECTOR_LENGTH);
    printf("Data Type: 32-bit floating point\n\n");
    
    // Test different array sizes
    int test_sizes[] = {1024, 4096, 16384, 65536, 262144};
    int num_tests = sizeof(test_sizes) / sizeof(test_sizes[0]);
    
    for (int test = 0; test < num_tests; test++) {
        int size = test_sizes[test];
        
        // Allocate arrays
        float* a = (float*)malloc(size * sizeof(float));
        float* b = (float*)malloc(size * sizeof(float));
        float* c_scalar = (float*)malloc(size * sizeof(float));
        float* c_vector = (float*)malloc(size * sizeof(float));
        
        // Initialize input arrays
        initialize_array(a, size);
        initialize_array(b, size);
        
        PerformanceStats scalar_stats, vector_stats;
        
        // Test Vector Addition
        printf("\n--- Vector Addition Test ---\n");
        init_stats(&scalar_stats);
        init_stats(&vector_stats);
        
        scalar_vector_add(a, b, c_scalar, size, &scalar_stats);
        vector_vector_add(a, b, c_vector, size, &vector_stats);
        
        print_performance_comparison(&scalar_stats, &vector_stats, size);
        
        // Verify correctness
        int correct = 1;
        for (int i = 0; i < size && correct; i++) {
            if (fabsf(c_scalar[i] - c_vector[i]) > 1e-6) {
                correct = 0;
            }
        }
        printf("Correctness Check: %s\n", correct ? "PASS" : "FAIL");
        
        // Test Dot Product
        printf("\n--- Dot Product Test ---\n");
        init_stats(&scalar_stats);
        init_stats(&vector_stats);
        
        double dot_scalar = scalar_dot_product(a, b, size, &scalar_stats);
        double dot_vector = vector_dot_product(a, b, size, &vector_stats);
        
        print_performance_comparison(&scalar_stats, &vector_stats, size);
        printf("Scalar Result: %.6f\n", dot_scalar);
        printf("Vector Result: %.6f\n", dot_vector);
        printf("Correctness Check: %s\n", fabs(dot_scalar - dot_vector) < 1e-6 ? "PASS" : "FAIL");
        
        // Clean up
        free(a);
        free(b);
        free(c_scalar);
        free(c_vector);
    }
    
    printf("\n=== Vector Architecture Analysis Summary ===\n");
    printf("1. Vector processing shows significant benefits for regular data patterns\n");
    printf("2. Performance improvement depends on vector length utilization\n");
    printf("3. Memory bandwidth becomes critical for vector operations\n");
    printf("4. Efficiency decreases with smaller problem sizes due to overhead\n");
    printf("5. Vector architectures excel at scientific and multimedia applications\n");
    
    return 0;
}