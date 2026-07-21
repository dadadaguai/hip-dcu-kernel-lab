#include <vector>

// CPU版本: 1D卷积
void conv1d_cpu(const float* input, const float* kernel, float* output, int N, int K) {
    for (int i = 0; i < N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < K; j++) {
            if (i + j < N) {
                sum += input[i + j] * kernel[j];
            }
        }
        output[i] = sum;
    }
}
