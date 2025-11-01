#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#define SIMD_AVAILABLE 1
#else
#define SIMD_AVAILABLE 0
#endif

// SIMD operation parameters
#define SIMD_WIDTH 4  // 4 floats in 128-bit NEON register
#define MAX_ARRAY_SIZE 1024*1024
#define NUM_TRIALS 100

// Performance statistics structure
typedef struct {
    long long scalar_operations;
    long long simd_operations;
    long long memory_operations;
    double execution_time;
    double cache_hit_rate;
} SIMDStats;

// Initialize statistics
void init_simd_stats(SIMDStats* stats) {
    stats->scalar_operations = 0;
    stats->simd_operations = 0;
    stats->memory_operations = 0;
    stats->execution_time = 0.0;
    stats->cache_hit_rate = 0.0;
}

// Scalar vector addition implementation
void scalar_vector_add(const float* a, const float* b, float* result, int size, SIMDStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < size; i++) {
        result[i] = a[i] + b[i];
        stats->scalar_operations++;
        stats->memory_operations += 3; // 2 loads + 1 store
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// SIMD vector addition using ARM NEON
void simd_vector_add(const float* a, const float* b, float* result, int size, SIMDStats* stats) {
    clock_t start = clock();
    
#if SIMD_AVAILABLE
    int simd_size = size - (size % SIMD_WIDTH);
    
    // Process 4 elements at a time using NEON
    for (int i = 0; i < simd_size; i += SIMD_WIDTH) {
        float32x4_t va = vld1q_f32(&a[i]);      // Load 4 floats from a
        float32x4_t vb = vld1q_f32(&b[i]);      // Load 4 floats from b
        float32x4_t vresult = vaddq_f32(va, vb); // SIMD addition
        vst1q_f32(&result[i], vresult);         // Store 4 floats to result
        
        stats->simd_operations++;
        stats->memory_operations += 3; // 2 vector loads + 1 vector store
    }
    
    // Handle remaining elements with scalar operations
    for (int i = simd_size; i < size; i++) {
        result[i] = a[i] + b[i];
        stats->scalar_operations++;
        stats->memory_operations += 3;
    }
#else
    // Fallback to scalar implementation
    scalar_vector_add(a, b, result, size, stats);
    return;
#endif
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Scalar dot product implementation
float scalar_dot_product(const float* a, const float* b, int size, SIMDStats* stats) {
    clock_t start = clock();
    float result = 0.0f;
    
    for (int i = 0; i < size; i++) {
        result += a[i] * b[i];
        stats->scalar_operations += 2; // multiply + add
        stats->memory_operations += 2; // 2 loads
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    return result;
}

// SIMD dot product using ARM NEON
float simd_dot_product(const float* a, const float* b, int size, SIMDStats* stats) {
    clock_t start = clock();
    float result = 0.0f;
    
#if SIMD_AVAILABLE
    int simd_size = size - (size % SIMD_WIDTH);
    float32x4_t sum_vec = vdupq_n_f32(0.0f); // Initialize accumulator
    
    // Process 4 elements at a time
    for (int i = 0; i < simd_size; i += SIMD_WIDTH) {
        float32x4_t va = vld1q_f32(&a[i]);           // Load 4 floats from a
        float32x4_t vb = vld1q_f32(&b[i]);           // Load 4 floats from b
        float32x4_t vmul = vmulq_f32(va, vb);        // SIMD multiply
        sum_vec = vaddq_f32(sum_vec, vmul);          // SIMD accumulate
        
        stats->simd_operations += 2; // multiply + add operations
        stats->memory_operations += 2; // 2 vector loads
    }
    
    // Horizontal reduction of the accumulator
    float32x2_t sum_pair = vadd_f32(vget_low_f32(sum_vec), vget_high_f32(sum_vec));
    result = vget_lane_f32(vpadd_f32(sum_pair, sum_pair), 0);
    
    // Handle remaining elements with scalar operations
    for (int i = simd_size; i < size; i++) {
        result += a[i] * b[i];
        stats->scalar_operations += 2;
        stats->memory_operations += 2;
    }
#else
    // Fallback to scalar implementation
    result = scalar_dot_product(a, b, size, stats);
    return result;
#endif
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    return result;
}

// Matrix-vector multiplication (scalar)
void scalar_matrix_vector_multiply(const float** matrix, const float* vector, float* result, 
                                 int rows, int cols, SIMDStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < rows; i++) {
        result[i] = 0.0f;
        for (int j = 0; j < cols; j++) {
            result[i] += matrix[i][j] * vector[j];
            stats->scalar_operations += 2; // multiply + add
            stats->memory_operations += 2; // matrix + vector element
        }
        stats->memory_operations += 1; // store result
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Matrix-vector multiplication (SIMD)
void simd_matrix_vector_multiply(const float** matrix, const float* vector, float* result,
                               int rows, int cols, SIMDStats* stats) {
    clock_t start = clock();
    
#if SIMD_AVAILABLE
    for (int i = 0; i < rows; i++) {
        result[i] = 0.0f;
        int simd_cols = cols - (cols % SIMD_WIDTH);
        float32x4_t sum_vec = vdupq_n_f32(0.0f);
        
        // Process 4 columns at a time
        for (int j = 0; j < simd_cols; j += SIMD_WIDTH) {
            float32x4_t mat_vec = vld1q_f32(&matrix[i][j]);
            float32x4_t vec_vec = vld1q_f32(&vector[j]);
            float32x4_t mul_vec = vmulq_f32(mat_vec, vec_vec);
            sum_vec = vaddq_f32(sum_vec, mul_vec);
            
            stats->simd_operations += 2; // multiply + add
            stats->memory_operations += 2; // matrix + vector loads
        }
        
        // Horizontal reduction
        float32x2_t sum_pair = vadd_f32(vget_low_f32(sum_vec), vget_high_f32(sum_vec));
        result[i] = vget_lane_f32(vpadd_f32(sum_pair, sum_pair), 0);
        
        // Handle remaining columns
        for (int j = simd_cols; j < cols; j++) {
            result[i] += matrix[i][j] * vector[j];
            stats->scalar_operations += 2;
            stats->memory_operations += 2;
        }
        
        stats->memory_operations += 1; // store result
    }
#else
    scalar_matrix_vector_multiply(matrix, vector, result, rows, cols, stats);
    return;
#endif
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// Initialize array with random values
void initialize_array(float* array, int size) {
    for (int i = 0; i < size; i++) {
        array[i] = (float)rand() / RAND_MAX * 100.0f;
    }
}

// Print performance comparison
void print_simd_performance(SIMDStats* scalar_stats, SIMDStats* simd_stats, int size) {
    printf("\n=== SIMD Performance Analysis (Size: %d) ===\n", size);
    
    printf("Scalar Implementation:\n");
    printf("  Execution Time: %.6f seconds\n", scalar_stats->execution_time);
    printf("  Scalar Operations: %lld\n", scalar_stats->scalar_operations);
    printf("  Memory Operations: %lld\n", scalar_stats->memory_operations);
    
    printf("\nSIMD Implementation:\n");
    printf("  Execution Time: %.6f seconds\n", simd_stats->execution_time);
    printf("  SIMD Operations: %lld (equivalent to %lld scalar ops)\n", 
           simd_stats->simd_operations, simd_stats->simd_operations * SIMD_WIDTH);
    printf("  Scalar Operations: %lld\n", simd_stats->scalar_operations);
    printf("  Memory Operations: %lld\n", simd_stats->memory_operations);
    
    if (scalar_stats->execution_time > 0) {
        double speedup = scalar_stats->execution_time / simd_stats->execution_time;
        double efficiency = speedup / SIMD_WIDTH * 100.0;
        
        printf("\nPerformance Metrics:\n");
        printf("  Speedup: %.2fx\n", speedup);
        printf("  SIMD Efficiency: %.1f%%\n", efficiency);
        printf("  SIMD Utilization: %.1f%%\n", 
               (double)(simd_stats->simd_operations * SIMD_WIDTH) / 
               (simd_stats->simd_operations * SIMD_WIDTH + simd_stats->scalar_operations) * 100);
    }
}

int main() {
    srand(time(NULL));
    
    printf("ARM NEON SIMD Performance Analysis\n");
    printf("==================================\n");
    printf("SIMD Width: %d elements (128-bit)\n", SIMD_WIDTH);
    printf("SIMD Available: %s\n", SIMD_AVAILABLE ? "Yes" : "No");
    printf("Data Type: 32-bit floating point\n\n");
    
    if (!SIMD_AVAILABLE) {
        printf("Warning: ARM NEON not available. Using scalar fallback.\n\n");
    }
    
    // Test different array sizes
    int test_sizes[] = {1000, 10000, 100000, 1000000};
    int num_tests = sizeof(test_sizes) / sizeof(test_sizes[0]);
    
    for (int test = 0; test < num_tests; test++) {
        int size = test_sizes[test];
        
        // Allocate aligned memory for better SIMD performance
        float* a = (float*)aligned_alloc(16, size * sizeof(float));
        float* b = (float*)aligned_alloc(16, size * sizeof(float));
        float* result_scalar = (float*)aligned_alloc(16, size * sizeof(float));
        float* result_simd = (float*)aligned_alloc(16, size * sizeof(float));
        
        if (!a || !b || !result_scalar || !result_simd) {
            printf("Memory allocation failed for size %d\n", size);
            continue;
        }
        
        // Initialize input arrays
        initialize_array(a, size);
        initialize_array(b, size);
        
        // Test Vector Addition
        printf("\n--- Vector Addition Test ---\n");
        SIMDStats scalar_stats, simd_stats;
        init_simd_stats(&scalar_stats);
        init_simd_stats(&simd_stats);
        
        scalar_vector_add(a, b, result_scalar, size, &scalar_stats);
        simd_vector_add(a, b, result_simd, size, &simd_stats);
        
        print_simd_performance(&scalar_stats, &simd_stats, size);
        
        // Verify correctness
        int correct = 1;
        for (int i = 0; i < size && correct; i++) {
            if (fabs(result_scalar[i] - result_simd[i]) > 1e-5) {
                correct = 0;
                printf("Mismatch at index %d: scalar=%.6f, simd=%.6f\n", 
                       i, result_scalar[i], result_simd[i]);
            }
        }
        printf("Correctness Check: %s\n", correct ? "PASS" : "FAIL");
        
        // Test Dot Product
        printf("\n--- Dot Product Test ---\n");
        init_simd_stats(&scalar_stats);
        init_simd_stats(&simd_stats);
        
        float dot_scalar = scalar_dot_product(a, b, size, &scalar_stats);
        float dot_simd = simd_dot_product(a, b, size, &simd_stats);
        
        print_simd_performance(&scalar_stats, &simd_stats, size);
        printf("Scalar Result: %.6f\n", dot_scalar);
        printf("SIMD Result: %.6f\n", dot_simd);
        printf("Correctness Check: %s\n", fabs(dot_scalar - dot_simd) < 1e-4 ? "PASS" : "FAIL");
        
        // Clean up
        free(a);
        free(b);
        free(result_scalar);
        free(result_simd);
    }
    
    printf("\n=== SIMD Analysis Summary ===\n");
    printf("1. SIMD provides significant speedup for compute-intensive operations\n");
    printf("2. Memory-bound operations show limited SIMD benefits\n");
    printf("3. Data alignment is crucial for optimal SIMD performance\n");
    printf("4. Efficiency depends on vector utilization and arithmetic intensity\n");
    printf("5. ARM NEON excels at multimedia and signal processing workloads\n");
    
    return 0;
}