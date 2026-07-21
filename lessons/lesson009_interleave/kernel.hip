#include <hip/hip_runtime.h>

// TODO: 实现数组交错 kernel
// 将两个数组 A 和 B 交错合并到 C: C = [A[0], B[0], A[1], B[1], ...]
__global__ void interleave_kernel(const float* A, const float* B, float* C, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     C[2 * idx] = A[idx];
    //     C[2 * idx + 1] = B[idx];
    // }
}

void interleave_gpu(const float* d_A, const float* d_B, float* d_C, int n) {
    // int bs = 256, gs = (n + bs - 1) / bs;
    // interleave_kernel<<<gs, bs>>>(d_A, d_B, d_C, n);
}
