#include <hip/hip_runtime.h>

// TODO: 实现 batched GEMM kernel
// 提示: 在 general GEMM 基础上增加 batch 维度
__global__ void batched_gemm_kernel(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    // int b = blockIdx.z;
    // 每个 z 层处理一个 batch
}

void batched_gemm_gpu(const float* d_A, const float* d_B, float* d_C, int batch, int M, int N, int K) {
    // dim3 block(16, 16);
    // dim3 grid((N+15)/16, (M+15)/16, batch);
    // batched_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, batch, M, N, K);
}
