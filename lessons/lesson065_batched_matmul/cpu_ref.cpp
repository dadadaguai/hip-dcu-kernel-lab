// CPU参考实现: 批量矩阵乘法
void batched_matmul_cpu(const float* A, const float* B, float* C,
                        int batch, int M, int K, int N) {
    for (int b = 0; b < batch; b++) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[b * M * K + i * K + k] * B[b * K * N + k * N + j];
                }
                C[b * M * N + i * N + j] = sum;
            }
        }
    }
}
