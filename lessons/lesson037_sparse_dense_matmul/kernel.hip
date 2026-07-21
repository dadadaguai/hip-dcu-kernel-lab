#include <hip/hip_runtime.h>

// TODO: 实现稀疏矩阵乘稠密矩阵 kernel
// C[i,j] = sum_k A[i,k] * B[k,j]
// A 是稀疏矩阵 (60-70%为零), 可跳过零元素优化
__global__ void spmm_kernel(const float* A, const float* B, float* C,
                            int M, int N, int K) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (row < M && col < K) {
    //     float sum = 0.0f;
    //     for (int k = 0; k < N; k++) {
    //         float a_val = A[row * N + k];
    //         if (a_val != 0.0f) {
    //             sum += a_val * B[k * K + col];
    //         }
    //     }
    //     C[row * K + col] = sum;
    // }
}

void spmm_gpu(const float* d_A, const float* d_B, float* d_C,
              int M, int N, int K) {
    // dim3 block(16, 16);
    // dim3 grid((K + 15) / 16, (M + 15) / 16);
    // spmm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}
