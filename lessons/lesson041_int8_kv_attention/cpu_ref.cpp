#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

// CPU版本: INT8 KV Cache Attention
void int8_kv_attn_cpu(const float* Q, const int8_t* K_int8, const int8_t* V_int8,
                      const float* k_scale, const float* v_scale, float* output,
                      int num_heads, int seq_len, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    for (int h = 0; h < num_heads; h++) {
        std::vector<float> scores(seq_len);
        float max_s = -1e30f;
        for (int s = 0; s < seq_len; s++) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                float k_val = (float)K_int8[(h * seq_len + s) * head_dim + d] * k_scale[h * seq_len + s];
                dot += Q[h * head_dim + d] * k_val;
            }
            scores[s] = dot * scale;
            max_s = std::max(max_s, scores[s]);
        }
        float sum_exp = 0.0f;
        for (int s = 0; s < seq_len; s++) { scores[s] = expf(scores[s] - max_s); sum_exp += scores[s]; }
        for (int s = 0; s < seq_len; s++) scores[s] /= sum_exp;

        for (int d = 0; d < head_dim; d++) {
            float val = 0.0f;
            for (int s = 0; s < seq_len; s++) {
                float v_val = (float)V_int8[(h * seq_len + s) * head_dim + d] * v_scale[h * seq_len + s];
                val += scores[s] * v_val;
            }
            output[h * head_dim + d] = val;
        }
    }
}
