#include <hip/hip_runtime.h>

// TODO: 实现线性递推
// h[b, 0] = x[b, 0]
// h[b, t] = a[b, t] * h[b, t-1] + x[b, t]
// 注意: 这是顺序依赖的，每个batch可以并行处理
__global__ void linear_recurrence_kernel(const float* a, const float* x, float* h, int B, int L) {
    // int b = blockIdx.x * blockDim.x + threadIdx.x;
    // if (b >= B) return;
    //
    // // 每个线程处理一个batch的整个序列
    // h[b * L + 0] = x[b * L + 0];
    // for (int t = 1; t < L; t++) {
    //     h[b * L + t] = a[b * L + t] * h[b * L + t - 1] + x[b * L + t];
    // }
}

void linear_recurrence_gpu(const float* d_a, const float* d_x, float* d_h, int B, int L) {
    // int block_size = 256;
    // int grid_size = (B + block_size - 1) / block_size;
    // linear_recurrence_kernel<<<grid_size, block_size>>>(d_a, d_x, d_h, B, L);
}
