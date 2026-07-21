#include <vector>
#include <cmath>
#include <cfloat>

// CPU版本: MoE Top-K Gating
void moe_topk_gating_cpu(const float* logits, float* topk_weights, int* topk_indices,
                         int M, int E, int k) {
    for (int row = 0; row < M; row++) {
        const float* row_logits = logits + row * E;
        std::vector<int> used(E, 0);

        for (int ki = 0; ki < k; ki++) {
            float max_val = -FLT_MAX;
            int max_idx = -1;
            for (int e = 0; e < E; e++) {
                if (!used[e] && row_logits[e] > max_val) {
                    max_val = row_logits[e];
                    max_idx = e;
                }
            }
            topk_indices[row * k + ki] = max_idx;
            if (max_idx >= 0) used[max_idx] = 1;
        }

        float max_v = row_logits[topk_indices[row * k]];
        for (int ki = 1; ki < k; ki++)
            max_v = fmaxf(max_v, row_logits[topk_indices[row * k + ki]]);
        float sum_exp = 0.0f;
        for (int ki = 0; ki < k; ki++) {
            topk_weights[row * k + ki] = expf(row_logits[topk_indices[row * k + ki]] - max_v);
            sum_exp += topk_weights[row * k + ki];
        }
        for (int ki = 0; ki < k; ki++) topk_weights[row * k + ki] /= sum_exp;
    }
}
