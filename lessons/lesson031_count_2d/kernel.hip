#include <hip/hip_runtime.h>

// TODO: 实现统计2D数组中值等于k的元素个数
// 使用 atomicAdd 进行并行计数
__global__ void count_2d_kernel(const int* input, int* output, int n, int k) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     if (input[idx] == k) {
    //         atomicAdd(output, 1);
    //     }
    // }
}

void count_2d_gpu(const int* d_input, int* d_output, int n, int k) {
    // hipMemset(d_output, 0, sizeof(int));
    // int bs = 256;
    // int gs = (n + bs - 1) / bs;
    // count_2d_kernel<<<gs, bs>>>(d_input, d_output, n, k);
}
