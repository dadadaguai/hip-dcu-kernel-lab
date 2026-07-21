#include <vector>

// CPU版本: 矩阵转置
void matrix_transpose_cpu(const float* A, float* B, int M, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            B[j * M + i] = A[i * N + j];
        }
    }
}
