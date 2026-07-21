#include <hip/hip_runtime.h>

// TODO: 实现矩阵乘法 kernel: C = A * B
// A: M x K, B: K x N, C: M x N
__global__ void matrix_mul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row < M && col < N) {
    //     float sum = 0.0f;
    //     for (int k = 0; k < K; k++) {
    //         sum += A[row * K + k] * B[k * N + col];
    //     }
    //     C[row * N + col] = sum;
    // }
}

void matrix_mul_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16);
    // matrix_mul_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}
