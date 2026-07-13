#include <hip/hip_runtime.h>

// TODO: 实现 small GEMM kernel (16x16)
// 提示: 使用 shared memory 加载 A 和 B 的分块
__global__ void small_gemm_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // int row = threadIdx.y, col = threadIdx.x;
    // __shared__ float sA[16][16], sB[16][16];
    // if (row < M && col < K) sA[row][col] = A[row*K+col];
    // if (row < K && col < N) sB[row][col] = B[row*N+col];
    // __syncthreads();
    // float sum = 0.0f;
    // for (int k = 0; k < K; k++) sum += sA[row][k] * sB[k][col];
    // if (row < M && col < N) C[row*N+col] = sum;
}

void small_gemm_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N, int K) {
    // dim3 block(16, 16);
    // small_gemm_kernel<<<1, block>>>(d_A, d_B, d_C, M, N, K);
}
