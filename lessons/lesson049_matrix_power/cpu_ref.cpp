#include <vector>

// CPU版本: 矩阵幂
void matrix_power_cpu(const float* input, float* output, int N, int P) {
    std::vector<float> result(N * N), temp(N * N);
    for (int i = 0; i < N * N; i++) result[i] = input[i];

    for (int p = 1; p < P; p++) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < N; k++)
                    sum += result[i * N + k] * input[k * N + j];
                temp[i * N + j] = sum;
            }
        for (int i = 0; i < N * N; i++) result[i] = temp[i];
    }
    for (int i = 0; i < N * N; i++) output[i] = result[i];
}
