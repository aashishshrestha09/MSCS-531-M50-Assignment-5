#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// GPU-style parallel processing simulation
#define MAX_THREADS 32
#define MAX_ARRAY_SIZE 1024*1024
#define BLOCK_SIZE 256
#define GRID_SIZE 1024

// Thread data structure for parallel execution
typedef struct {
    int thread_id;
    int num_threads;
    int start_idx;
    int end_idx;
    void* input_data;
    void* output_data;
    void* params;
} ThreadData;

// Performance statistics for GPU simulation
typedef struct {
    long long parallel_operations;
    long long memory_transfers;
    long long thread_launches;
    double execution_time;
    double memory_bandwidth;
    double thread_efficiency;
} GPUStats;

// Matrix multiplication parameters
typedef struct {
    float* A;
    float* B;
    float* C;
    int M, N, K;
} MatrixParams;

// Vector operation parameters
typedef struct {
    float* input1;
    float* input2;
    float* output;
    int size;
    float scalar;
} VectorParams;

// Initialize GPU statistics
void init_gpu_stats(GPUStats* stats) {
    stats->parallel_operations = 0;
    stats->memory_transfers = 0;
    stats->thread_launches = 0;
    stats->execution_time = 0.0;
    stats->memory_bandwidth = 0.0;
    stats->thread_efficiency = 0.0;
}

// Serial matrix multiplication
void serial_matrix_multiply(float* A, float* B, float* C, int M, int N, int K, GPUStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
                stats->parallel_operations++;
            }
            C[i * N + j] = sum;
        }
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// GPU-style parallel matrix multiplication thread function
void* gpu_matrix_multiply_thread(void* arg) {
    ThreadData* data = (ThreadData*)arg;
    MatrixParams* params = (MatrixParams*)data->params;
    
    int start_row = data->start_idx;
    int end_row = data->end_idx;
    
    // Each thread computes a subset of rows
    for (int i = start_row; i < end_row; i++) {
        for (int j = 0; j < params->N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < params->K; k++) {
                sum += params->A[i * params->K + k] * params->B[k * params->N + j];
            }
            params->C[i * params->N + j] = sum;
        }
    }
    
    pthread_exit(NULL);
}

// GPU-style parallel matrix multiplication
void gpu_matrix_multiply(float* A, float* B, float* C, int M, int N, int K, 
                        int num_threads, GPUStats* stats) {
    clock_t start = clock();
    
    pthread_t threads[MAX_THREADS];
    ThreadData thread_data[MAX_THREADS];
    MatrixParams params = {A, B, C, M, N, K};
    
    int rows_per_thread = M / num_threads;
    int remaining_rows = M % num_threads;
    
    // Launch threads (simulate GPU kernel launch)
    for (int t = 0; t < num_threads; t++) {
        thread_data[t].thread_id = t;
        thread_data[t].num_threads = num_threads;
        thread_data[t].start_idx = t * rows_per_thread;
        thread_data[t].end_idx = (t + 1) * rows_per_thread;
        if (t == num_threads - 1) {
            thread_data[t].end_idx += remaining_rows;
        }
        thread_data[t].params = &params;
        
        pthread_create(&threads[t], NULL, gpu_matrix_multiply_thread, &thread_data[t]);
        stats->thread_launches++;
    }
    
    // Wait for all threads to complete (simulate GPU synchronization)
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    
    stats->parallel_operations = (long long)M * N * K;
    stats->memory_transfers = (long long)(M * K + K * N + M * N) * sizeof(float);
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    
    // Calculate derived metrics
    stats->memory_bandwidth = stats->memory_transfers / (stats->execution_time * 1e9); // GB/s
    stats->thread_efficiency = (double)stats->parallel_operations / 
                              (num_threads * stats->execution_time);
}

// Serial vector addition
void serial_vector_add(float* a, float* b, float* c, int size, GPUStats* stats) {
    clock_t start = clock();
    
    for (int i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
        stats->parallel_operations++;
    }
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
}

// GPU-style parallel vector addition thread function
void* gpu_vector_add_thread(void* arg) {
    ThreadData* data = (ThreadData*)arg;
    VectorParams* params = (VectorParams*)data->params;
    
    int start_idx = data->start_idx;
    int end_idx = data->end_idx;
    
    // Each thread processes a chunk of the vector
    for (int i = start_idx; i < end_idx; i++) {
        params->output[i] = params->input1[i] + params->input2[i];
    }
    
    pthread_exit(NULL);
}

// GPU-style parallel vector addition
void gpu_vector_add(float* a, float* b, float* c, int size, int num_threads, GPUStats* stats) {
    clock_t start = clock();
    
    pthread_t threads[MAX_THREADS];
    ThreadData thread_data[MAX_THREADS];
    VectorParams params = {a, b, c, size, 0.0f};
    
    int elements_per_thread = size / num_threads;
    int remaining_elements = size % num_threads;
    
    // Launch threads
    for (int t = 0; t < num_threads; t++) {
        thread_data[t].thread_id = t;
        thread_data[t].num_threads = num_threads;
        thread_data[t].start_idx = t * elements_per_thread;
        thread_data[t].end_idx = (t + 1) * elements_per_thread;
        if (t == num_threads - 1) {
            thread_data[t].end_idx += remaining_elements;
        }
        thread_data[t].params = &params;
        
        pthread_create(&threads[t], NULL, gpu_vector_add_thread, &thread_data[t]);
        stats->thread_launches++;
    }
    
    // Synchronize threads
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    
    stats->parallel_operations = size;
    stats->memory_transfers = 3 * size * sizeof(float); // 2 reads + 1 write
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    
    // Calculate metrics
    stats->memory_bandwidth = stats->memory_transfers / (stats->execution_time * 1e9);
    stats->thread_efficiency = (double)stats->parallel_operations / 
                              (num_threads * stats->execution_time);
}

// Convolution kernel (GPU-style parallel)
void* gpu_convolution_thread(void* arg) {
    ThreadData* data = (ThreadData*)arg;
    float** params_array = (float**)data->params;
    float* input = params_array[0];
    float* kernel = params_array[1];
    float* output = params_array[2];
    int input_size = (int)(intptr_t)params_array[3];
    int kernel_size = (int)(intptr_t)params_array[4];
    
    int start_idx = data->start_idx;
    int end_idx = data->end_idx;
    int half_kernel = kernel_size / 2;
    
    // Each thread computes convolution for assigned output elements
    for (int i = start_idx; i < end_idx; i++) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; k++) {
            int input_idx = i - half_kernel + k;
            if (input_idx >= 0 && input_idx < input_size) {
                sum += input[input_idx] * kernel[k];
            }
        }
        output[i] = sum;
    }
    
    pthread_exit(NULL);
}

// GPU-style parallel convolution
void gpu_convolution(float* input, float* kernel, float* output, 
                    int input_size, int kernel_size, int num_threads, GPUStats* stats) {
    clock_t start = clock();
    
    pthread_t threads[MAX_THREADS];
    ThreadData thread_data[MAX_THREADS];
    
    // Pack parameters for thread function
    float* params_array[5];
    params_array[0] = input;
    params_array[1] = kernel;
    params_array[2] = output;
    params_array[3] = (float*)(intptr_t)input_size;
    params_array[4] = (float*)(intptr_t)kernel_size;
    
    int output_size = input_size - kernel_size + 1;
    int elements_per_thread = output_size / num_threads;
    int remaining_elements = output_size % num_threads;
    
    // Launch threads
    for (int t = 0; t < num_threads; t++) {
        thread_data[t].thread_id = t;
        thread_data[t].num_threads = num_threads;
        thread_data[t].start_idx = t * elements_per_thread;
        thread_data[t].end_idx = (t + 1) * elements_per_thread;
        if (t == num_threads - 1) {
            thread_data[t].end_idx += remaining_elements;
        }
        thread_data[t].params = params_array;
        
        pthread_create(&threads[t], NULL, gpu_convolution_thread, &thread_data[t]);
        stats->thread_launches++;
    }
    
    // Synchronize
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    
    stats->parallel_operations = (long long)output_size * kernel_size;
    stats->memory_transfers = (input_size + kernel_size + output_size) * sizeof(float);
    
    clock_t end = clock();
    stats->execution_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    
    stats->memory_bandwidth = stats->memory_transfers / (stats->execution_time * 1e9);
    stats->thread_efficiency = (double)stats->parallel_operations / 
                              (num_threads * stats->execution_time);
}

// Initialize array with random values
void initialize_array(float* array, int size) {
    for (int i = 0; i < size; i++) {
        array[i] = (float)rand() / RAND_MAX;
    }
}

// Print GPU performance comparison
void print_gpu_performance(GPUStats* serial_stats, GPUStats* gpu_stats, 
                          int num_threads, const char* operation) {
    printf("\n=== GPU-Style %s Performance ===\n", operation);
    
    printf("Serial Implementation:\n");
    printf("  Execution Time: %.6f seconds\n", serial_stats->execution_time);
    printf("  Operations: %lld\n", serial_stats->parallel_operations);
    
    printf("\nGPU-Style Parallel (%d threads):\n", num_threads);
    printf("  Execution Time: %.6f seconds\n", gpu_stats->execution_time);
    printf("  Operations: %lld\n", gpu_stats->parallel_operations);
    printf("  Thread Launches: %lld\n", gpu_stats->thread_launches);
    printf("  Memory Transfers: %.2f MB\n", gpu_stats->memory_transfers / (1024.0 * 1024.0));
    
    if (serial_stats->execution_time > 0 && gpu_stats->execution_time > 0) {
        double speedup = serial_stats->execution_time / gpu_stats->execution_time;
        double efficiency = speedup / num_threads * 100.0;
        double throughput = gpu_stats->parallel_operations / gpu_stats->execution_time / 1e6; // MOps/s
        
        printf("\nPerformance Metrics:\n");
        printf("  Speedup: %.2fx\n", speedup);
        printf("  Parallel Efficiency: %.1f%%\n", efficiency);
        printf("  Throughput: %.1f MOps/sec\n", throughput);
        printf("  Memory Bandwidth: %.2f GB/s\n", gpu_stats->memory_bandwidth);
        printf("  Thread Efficiency: %.1f ops/thread/sec\n", gpu_stats->thread_efficiency);
    }
}

int main() {
    srand(time(NULL));
    
    printf("GPU-Style Parallel Processing Simulation\n");
    printf("========================================\n");
    printf("Max Threads: %d\n", MAX_THREADS);
    printf("Simulation Type: Pthread-based parallel processing\n\n");
    
    // Test different thread counts
    int thread_counts[] = {1, 2, 4, 8, 16};
    int num_thread_tests = sizeof(thread_counts) / sizeof(thread_counts[0]);
    
    // Matrix multiplication test
    printf("=== Matrix Multiplication Test ===\n");
    int matrix_sizes[] = {64, 128, 256, 512};
    int num_matrix_tests = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);
    
    for (int size_idx = 0; size_idx < num_matrix_tests; size_idx++) {
        int size = matrix_sizes[size_idx];
        
        // Allocate matrices
        float* A = (float*)malloc(size * size * sizeof(float));
        float* B = (float*)malloc(size * size * sizeof(float));
        float* C_serial = (float*)malloc(size * size * sizeof(float));
        float* C_gpu = (float*)malloc(size * size * sizeof(float));
        
        initialize_array(A, size * size);
        initialize_array(B, size * size);
        
        printf("\nMatrix Size: %dx%d\n", size, size);
        
        // Serial execution
        GPUStats serial_stats, gpu_stats;
        init_gpu_stats(&serial_stats);
        serial_matrix_multiply(A, B, C_serial, size, size, size, &serial_stats);
        
        // Test different thread counts
        for (int t = 0; t < num_thread_tests; t++) {
            int num_threads = thread_counts[t];
            if (num_threads > MAX_THREADS) continue;
            
            init_gpu_stats(&gpu_stats);
            gpu_matrix_multiply(A, B, C_gpu, size, size, size, num_threads, &gpu_stats);
            
            if (t == num_thread_tests - 1) { // Print results for max threads
                print_gpu_performance(&serial_stats, &gpu_stats, num_threads, "Matrix Multiplication");
                
                // Verify correctness (check a few elements)
                int correct = 1;
                for (int i = 0; i < 10 && correct; i++) {
                    if (fabs(C_serial[i] - C_gpu[i]) > 1e-4) {
                        correct = 0;
                    }
                }
                printf("Correctness Check: %s\n", correct ? "PASS" : "FAIL");
            }
        }
        
        free(A);
        free(B);
        free(C_serial);
        free(C_gpu);
    }
    
    // Vector addition test
    printf("\n=== Vector Addition Test ===\n");
    int vector_sizes[] = {10000, 100000, 1000000};
    int num_vector_tests = sizeof(vector_sizes) / sizeof(vector_sizes[0]);
    
    for (int size_idx = 0; size_idx < num_vector_tests; size_idx++) {
        int size = vector_sizes[size_idx];
        
        float* a = (float*)malloc(size * sizeof(float));
        float* b = (float*)malloc(size * sizeof(float));
        float* c_serial = (float*)malloc(size * sizeof(float));
        float* c_gpu = (float*)malloc(size * sizeof(float));
        
        initialize_array(a, size);
        initialize_array(b, size);
        
        printf("\nVector Size: %d elements\n", size);
        
        GPUStats serial_stats, gpu_stats;
        init_gpu_stats(&serial_stats);
        serial_vector_add(a, b, c_serial, size, &serial_stats);
        
        init_gpu_stats(&gpu_stats);
        gpu_vector_add(a, b, c_gpu, size, 8, &gpu_stats); // Use 8 threads
        
        print_gpu_performance(&serial_stats, &gpu_stats, 8, "Vector Addition");
        
        free(a);
        free(b);
        free(c_serial);
        free(c_gpu);
    }
    
    printf("\n=== GPU Simulation Analysis Summary ===\n");
    printf("1. GPU-style parallelism excels at highly parallel, regular computations\n");
    printf("2. Performance scales well with thread count for compute-intensive workloads\n");
    printf("3. Memory bandwidth becomes limiting factor for simple operations\n");
    printf("4. Thread efficiency depends on workload granularity and synchronization\n");
    printf("5. Massive parallelism benefits from SIMT (Single Instruction, Multiple Thread) model\n");
    
    return 0;
}