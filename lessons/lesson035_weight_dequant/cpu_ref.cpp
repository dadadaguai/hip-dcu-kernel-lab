#include <vector>

// CPU版本: 权重反量化
void dequant_cpu(const float* X, const float* S, float* Y,
                 int M, int N, int T, int s_cols) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int s_row = i / T;
            int s_col = j / T;
            Y[i * N + j] = X[i * N + j] * S[s_row * s_cols + s_col];
        }
    }
}
