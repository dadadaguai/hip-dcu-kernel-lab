#include <cmath>
#include <cstring>

// CPU参考实现: 推测解码验证
void speculative_decoding_cpu(
    const int* draft_tokens, const float* draft_probs, const float* target_probs,
    const float* uniform_samples, int* output_tokens, int B, int T, int V) {

    for (int b = 0; b < B; b++) {
        memset(&output_tokens[b * (T + 1)], 0, (T + 1) * sizeof(int));

        for (int i = 0; i < T; i++) {
            int t_i = draft_tokens[b * T + i];
            float p_i = draft_probs[b * T * V + i * V + t_i];
            float q_i = target_probs[b * T * V + i * V + t_i];
            float alpha = fminf(1.0f, q_i / p_i);
            float u_i = uniform_samples[b * (T + 1) + i];

            if (u_i < alpha) {
                output_tokens[b * (T + 1) + i] = t_i;
            } else {
                // 拒绝，从调整分布重采样
                float r = uniform_samples[b * (T + 1) + T];
                float adj_sum = 0.0f;
                for (int v = 0; v < V; v++) {
                    float adj = fmaxf(0.0f, target_probs[b * T * V + i * V + v] -
                                          draft_probs[b * T * V + i * V + v]);
                    adj_sum += adj;
                }

                if (adj_sum > 0.0f) {
                    float cdf = 0.0f;
                    for (int v = 0; v < V; v++) {
                        float adj = fmaxf(0.0f, target_probs[b * T * V + i * V + v] -
                                              draft_probs[b * T * V + i * V + v]);
                        cdf += adj / adj_sum;
                        if (cdf >= r) {
                            output_tokens[b * (T + 1) + i] = v;
                            break;
                        }
                    }
                } else {
                    // 均匀分布回退
                    output_tokens[b * (T + 1) + i] = (int)(r * V);
                }
                break;
            }
        }

        // 检查是否全部接受，采样奖励token
        bool all_accepted = true;
        for (int i = 0; i < T; i++) {
            if (output_tokens[b * (T + 1) + i] == 0 && draft_tokens[b * T + i] != 0) {
                all_accepted = false;
                break;
            }
        }
        if (all_accepted) {
            float r = uniform_samples[b * (T + 1) + T];
            float cdf = 0.0f;
            for (int v = 0; v < V; v++) {
                cdf += target_probs[b * T * V + (T - 1) * V + v];
                if (cdf >= r) {
                    output_tokens[b * (T + 1) + T] = v;
                    break;
                }
            }
        }
    }
}
