#include <cmath>

// CPU参考实现: 组归一化 (Group Normalization)
void group_norm_cpu(const float* X, float* Y, const float* gamma, const float* beta,
                    int N, int C, int H, int W, int G, float eps) {
    int channels_per_group = C / G;
    int group_size = channels_per_group * H * W;

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < G; g++) {
            int c_start = g * channels_per_group;

            // 计算均值
            float sum = 0.0f;
            for (int c = c_start; c < c_start + channels_per_group; c++) {
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        sum += X[((n * C + c) * H + h) * W + w];
                    }
                }
            }
            float mean = sum / group_size;

            // 计算方差
            float var_sum = 0.0f;
            for (int c = c_start; c < c_start + channels_per_group; c++) {
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        float diff = X[((n * C + c) * H + h) * W + w] - mean;
                        var_sum += diff * diff;
                    }
                }
            }
            float var = var_sum / group_size;
            float inv_std = 1.0f / sqrtf(var + eps);

            // 归一化 + 缩放偏移
            for (int c = c_start; c < c_start + channels_per_group; c++) {
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        int idx = ((n * C + c) * H + h) * W + w;
                        float x_hat = (X[idx] - mean) * inv_std;
                        Y[idx] = gamma[c] * x_hat + beta[c];
                    }
                }
            }
        }
    }
}
