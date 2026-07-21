#include <hip/hip_runtime.h>

// TODO: 实现子数组求和
// 计算 input[S..E] 的和
__global__ void subarray_sum_kernel(const int* input, long long* partial_sums, int S, int E) {
    // extern __shared__ long long sdata[];
    // int tid = threadIdx.x;
    // int len = E - S + 1;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // // 每个线程计算局部和
    // long long local_sum = 0;
    // for (int i = idx; i < len; i += blockDim.x * gridDim.x) {
    //     local_sum += input[S + i];
    // }
    // sdata[tid] = local_sum;
    // __syncthreads();
    //
    // // Block内归约
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // if (tid == 0) partial_sums[blockIdx.x] = sdata[0];
}

void subarray_sum_gpu(const int* d_input, long long* d_output, int N, int S, int E) {
    // int len = E - S + 1;
    // int block_size = 256;
    // int grid_size = min(1024, (len + block_size - 1) / block_size);
    // long long* d_partial;
    // hipMalloc(&d_partial, grid_size * sizeof(long long));
    // subarray_sum_kernel<<<grid_size, block_size, block_size * sizeof(long long)>>>(
    //     d_input, d_partial, S, E);
    // // 最终归约
    // hipFree(d_partial);
}
