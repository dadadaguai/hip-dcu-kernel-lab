#include <vector>
#include <cmath>
#include <algorithm>

// CPU版本: Grouped Query Attention
void gqa_cpu(const float* Q, const float* K, const float* V, float* output,
             int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    int group_size = num_q_heads / num_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int h = 0; h < num_q_heads; h++) {
        int kv_h = h / group_size;
        for (int i = 0; i < seq_len; i++) {
            // 计算 scores
            std::vector<float> scores(seq_len);
            float max_score = -1e30f;
            for (int s = 0; s < seq_len; s++) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += Q[(h * seq_len + i) * head_dim + d] * K[(kv_h * seq_len + s) * head_dim + d];
                }
                scores[s] = dot * scale;
                max_score = std::max(max_score, scores[s]);
            }
            // softmax
            float sum_exp = 0.0f;
            for (int s = 0; s < seq_len; s++) {
                scores[s] = expf(scores[s] - max_score);
                sum_exp += scores[s];
            }
            for (int s = 0; s < seq_len; s++) scores[s] /= sum_exp;
            // output = weights @ V
            for (int d = 0; d < head_dim; d++) {
                float val = 0.0f;
                for (int s = 0; s < seq_len; s++) {
                    val += scores[s] * V[(kv_h * seq_len + s) * head_dim + d];
                }
                output[(h * seq_len + i) * head_dim + d] = val;
            }
        }
    }
}
