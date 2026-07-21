#include <hip/hip_runtime.h>

// TODO: 实现直方图计算
// 统计每个bin的出现次数，使用atomicAdd处理并发
__global__ void histogram_kernel(const int* input, int* histogram, int N) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < N) {
    //     atomicAdd(&histogram[input[idx]], 1);
    // }
}

void histogram_gpu(const int* d_input, int* d_histogram, int N, int num_bins) {
    // hipMemset(d_histogram, 0, num_bins * sizeof(int));
    // int block_size = 256;
    // int grid_size = (N + block_size - 1) / block_size;
    // histogram_kernel<<<grid_size, block_size>>>(d_input, d_histogram, N);
}
