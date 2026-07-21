#include <cmath>

// CPU参考实现: 逻辑回归 (梯度下降)
static float sigmoid_cpu(float z) {
    return 1.0f / (1.0f + expf(-z));
}

void logistic_regression_cpu(const float* X, const float* y, float* beta,
                             int n_samples, int n_features) {
    // 初始化beta为0
    for (int j = 0; j < n_features; j++)
        beta[j] = 0.0f;

    float lr = 0.5f;
    int iterations = 2000;

    for (int iter = 0; iter < iterations; iter++) {
        // 计算梯度
        for (int j = 0; j < n_features; j++) {
            float grad = 0.0f;
            for (int i = 0; i < n_samples; i++) {
                float z = 0.0f;
                for (int k = 0; k < n_features; k++)
                    z += X[i * n_features + k] * beta[k];
                float pred = sigmoid_cpu(z);
                grad += (pred - y[i]) * X[i * n_features + j];
            }
            grad /= n_samples;
            beta[j] -= lr * grad;
        }
    }
}
