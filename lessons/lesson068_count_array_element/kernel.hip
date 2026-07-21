#include <hip/hip_runtime.h>

// TODO: 实现数组元素计数
// 统计数组中值等于k的元素个数
__global__ void count_element_kernel(const int* input, int* partial_counts, int N, int k) {
    // extern __shared__ int sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // // 每个线程统计局部匹配数
    // int local_count = 0;
    // for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    //     if (input[i] == k) local_count++;
    // }
    // sdata[tid] = local_count;
    // __syncthreads();
    //
    // // Block内归约
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // if (tid == 0) partial_counts[blockIdx.x] = sdata[0];
}

void count_element_gpu(const int* d_input, int* d_output, int N, int k) {
    // int block_size = 256;
    // int grid_size = min(1024, (N + block_size - 1) / block_size);
    // int* d_partial;
    // hipMalloc(&d_partial, grid_size * sizeof(int));
    // count_element_kernel<<<grid_size, block_size, block_size * sizeof(int)>>>(
    //     d_input, d_partial, N, k);
    // // 最终归约
    // hipFree(d_partial);
}
