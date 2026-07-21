#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// TODO: 实现FP16批量矩阵乘法
// C[b][i][j] = Σ(k) A[b][i][k] * B[b][k][j]
// 累加使用FP32，结果转为FP16
__global__ void fp16_batched_matmul_kernel(const half* A, const half* B, half* C,
                                           int batch, int M, int K, int N) {
    // int b = blockIdx.z;
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // if (b >= batch || row >= M || col >= N) return;
    //
    // float sum = 0.0f;  // FP32累加
    // for (int k = 0; k < K; k++) {
    //     float a_val = __half2float(A[b * M * K + row * K + k]);
    //     float b_val = __half2float(B[b * K * N + k * N + col]);
    //     sum += a_val * b_val;
    // }
    // C[b * M * N + row * N + col] = __float2half(sum);
}

void fp16_batched_matmul_gpu(const half* d_A, const half* d_B, half* d_C,
                             int batch, int M, int K, int N) {
    // dim3 block(16, 16);
    // dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
    // fp16_batched_matmul_kernel<<<grid, block>>>(d_A, d_B, d_C, batch, M, K, N);
}
