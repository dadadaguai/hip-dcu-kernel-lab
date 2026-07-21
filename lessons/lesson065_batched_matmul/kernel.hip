#include <hip/hip_runtime.h>

// TODO: 实现批量矩阵乘法
// C[b][i][j] = Σ(k) A[b][i][k] * B[b][k][j]
__global__ void batched_matmul_kernel(const float* A, const float* B, float* C,
                                      int batch, int M, int K, int N) {
    // int b = blockIdx.z;
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (b >= batch || row >= M || col >= N) return;
    //
    // float sum = 0.0f;
    // for (int k = 0; k < K; k++) {
    //     sum += A[b * M * K + row * K + k] * B[b * K * N + k * N + col];
    // }
    // C[b * M * N + row * N + col] = sum;
}

void batched_matmul_gpu(const float* d_A, const float* d_B, float* d_C,
                        int batch, int M, int K, int N) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
    // batched_matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, batch, M, K, N);
}
