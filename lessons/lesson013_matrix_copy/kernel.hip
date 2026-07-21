#include <hip/hip_runtime.h>

// TODO: 实现矩阵拷贝 kernel: B = A
__global__ void matrix_copy_kernel(const float* A, float* B, int M, int N) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = M * N;
    // if (idx < total) {
    //     B[idx] = A[idx];
    // }
}

void matrix_copy_gpu(const float* d_A, float* d_B, int M, int N) {
    // int total = M * N;
    // int bs = 256, gs = (total + bs - 1) / bs;
    // matrix_copy_kernel<<<gs, bs>>>(d_A, d_B, M, N);
}
