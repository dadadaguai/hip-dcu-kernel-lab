#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// TODO: 实现 GEMM kernel
// C = alpha * (A x B) + beta * C
// A: M×K, B: K×N, C: M×N, 均为FP16, 行优先存储
// 累加使用FP32, 最终结果转回FP16
__global__ void gemm_kernel(const half* A, const half* B, half* C,
                            int M, int N, int K,
                            float alpha, float beta) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (row < M && col < N) {
    //     float sum = 0.0f;
    //     for (int k = 0; k < K; k++) {
    //         sum += __half2float(A[row * K + k]) * __half2float(B[k * N + col]);
    //     }
    //     float c_val = __half2float(C[row * N + col]);
    //     C[row * N + col] = __float2half(alpha * sum + beta * c_val);
    // }
}

void gemm_gpu(const half* d_A, const half* d_B, half* d_C,
              int M, int N, int K, float alpha, float beta) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16);
    // gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K, alpha, beta);
}
