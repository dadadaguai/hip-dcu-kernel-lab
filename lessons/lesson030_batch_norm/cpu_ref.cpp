#include <vector>
#include <cmath>

// CPU版本: Batch Normalization
void batchnorm_cpu(const float* input, float* output,
                   const float* gamma, const float* beta,
                   int N, int C, float eps) {
    for (int j = 0; j < C; j++) {
        float mean = 0.0f;
        for (int i = 0; i < N; i++) mean += input[i * C + j];
        mean /= (float)N;

        float var = 0.0f;
        for (int i = 0; i < N; i++) {
            float diff = input[i * C + j] - mean;
            var += diff * diff;
        }
        var /= (float)N;

        float inv_std = 1.0f / sqrtf(var + eps);
        for (int i = 0; i < N; i++) {
            output[i * C + j] = gamma[j] * (input[i * C + j] - mean) * inv_std + beta[j];
        }
    }
}
