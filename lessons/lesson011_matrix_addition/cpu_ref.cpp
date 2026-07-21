#include <vector>

// CPU版本: 矩阵加法
void matrix_add_cpu(const float* A, const float* B, float* C, int M, int N) {
    int total = M * N;
    for (int i = 0; i < total; i++) {
        C[i] = A[i] + B[i];
    }
}
