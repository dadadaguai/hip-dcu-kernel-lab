#include <hip/hip_runtime.h>

// TODO: 实现矩阵加法 kernel: C = A + B (element-wise)
__global__ void matrix_add_kernel(const float* A, const float* B, float* C, int M, int N) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = M * N;
    // if (idx < total) {
    //     C[idx] = A[idx] + B[idx];
    // }
}

void matrix_add_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N) {
    // int total = M * N;
    // int bs = 256, gs = (total + bs - 1) / bs;
    // matrix_add_kernel<<<gs, bs>>>(d_A, d_B, d_C, M, N);
}
