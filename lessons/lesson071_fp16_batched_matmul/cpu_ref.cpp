#include <hip/hip_fp16.h>

// CPU参考实现: FP16批量矩阵乘法
void fp16_batched_matmul_cpu(const half* A, const half* B, half* C,
                             int batch, int M, int K, int N) {
    for (int b = 0; b < batch; b++) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;  // FP32累加
                for (int k = 0; k < K; k++) {
                    float a_val = __half2float(A[b * M * K + i * K + k]);
                    float b_val = __half2float(B[b * K * N + k * N + j]);
                    sum += a_val * b_val;
                }
                C[b * M * N + i * N + j] = __float2half(sum);
            }
        }
    }
}
