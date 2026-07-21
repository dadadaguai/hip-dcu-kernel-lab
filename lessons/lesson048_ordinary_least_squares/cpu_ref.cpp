#include <vector>
#include <cmath>
#include <algorithm>

// CPU版本: OLS回归 β = (X^T X)^(-1) X^T y
void ols_cpu(const float* X, const float* y, float* beta, int n_samples, int n_features) {
    int p = n_features;
    std::vector<float> XtX(p * p, 0.0f), Xty(p, 0.0f);

    // 计算 X^T X
    for (int i = 0; i < p; i++)
        for (int j = 0; j < p; j++) {
            float sum = 0.0f;
            for (int s = 0; s < n_samples; s++)
                sum += X[s * p + i] * X[s * p + j];
            XtX[i * p + j] = sum;
        }

    // 计算 X^T y
    for (int i = 0; i < p; i++) {
        float sum = 0.0f;
        for (int s = 0; s < n_samples; s++)
            sum += X[s * p + i] * y[s];
        Xty[i] = sum;
    }

    // 高斯消元求解 XtX * beta = Xty
    std::vector<float> aug(p * (p + 1));
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) aug[i * (p + 1) + j] = XtX[i * p + j];
        aug[i * (p + 1) + p] = Xty[i];
    }

    for (int col = 0; col < p; col++) {
        int pivot = col;
        for (int row = col + 1; row < p; row++)
            if (fabsf(aug[row * (p + 1) + col]) > fabsf(aug[pivot * (p + 1) + col]))
                pivot = row;
        if (pivot != col)
            for (int j = 0; j <= p; j++) std::swap(aug[col * (p + 1) + j], aug[pivot * (p + 1) + j]);

        for (int row = col + 1; row < p; row++) {
            float factor = aug[row * (p + 1) + col] / aug[col * (p + 1) + col];
            for (int j = col; j <= p; j++)
                aug[row * (p + 1) + j] -= factor * aug[col * (p + 1) + j];
        }
    }

    // 回代
    for (int i = p - 1; i >= 0; i--) {
        float sum = aug[i * (p + 1) + p];
        for (int j = i + 1; j < p; j++)
            sum -= aug[i * (p + 1) + j] * beta[j];
        beta[i] = sum / aug[i * (p + 1) + i];
    }
}
