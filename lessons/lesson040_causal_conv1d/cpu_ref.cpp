#include <vector>

// CPU版本: 因果深度可分离1D卷积
void causal_conv1d_cpu(const float* x, const float* weight, const float* bias,
                       float* output, int B, int L, int D, int K) {
    for (int b = 0; b < B; b++) {
        for (int l = 0; l < L; l++) {
            for (int d = 0; d < D; d++) {
                float val = bias[d];
                for (int k = 0; k < K; k++) {
                    int pos = l - k;
                    if (pos >= 0) {
                        val += weight[d * K + k] * x[b * L * D + pos * D + d];
                    }
                }
                output[b * L * D + l * D + d] = val;
            }
        }
    }
}
