#include <vector>
#include <hip/hip_fp16.h>

// CPU版本: GEMM (C = alpha * A * B + beta * C)
void gemm_cpu(const half* A, const half* B, half* C,
              int M, int N, int K, float alpha, float beta) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
            }
            float c_val = __half2float(C[i * N + j]);
            C[i * N + j] = __float2half(alpha * sum + beta * c_val);
        }
    }
}
