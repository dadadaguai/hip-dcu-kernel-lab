#include <cmath>
#include <algorithm>

// CPU版本: 分类交叉熵损失
float cross_entropy_cpu(const float* logits, const int* true_labels, int N, int C) {
    float total_loss = 0.0f;
    for (int j = 0; j < N; j++) {
        const float* row = logits + j * C;
        int label = true_labels[j];
        float max_val = row[0];
        for (int k = 1; k < C; k++) max_val = std::max(max_val, row[k]);
        float sum_exp = 0.0f;
        for (int k = 0; k < C; k++) sum_exp += expf(row[k] - max_val);
        total_loss += logf(sum_exp) + max_val - row[label];
    }
    return total_loss / (float)N;
}
