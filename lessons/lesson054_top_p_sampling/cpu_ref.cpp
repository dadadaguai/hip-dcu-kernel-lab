#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

// CPU版本: Top-P采样
int top_p_sampling_cpu(const float* logits, float p, unsigned int seed, int vocab_size) {
    // 1. Softmax
    float max_val = logits[0];
    for (int i = 1; i < vocab_size; i++) max_val = std::max(max_val, logits[i]);
    std::vector<float> probs(vocab_size);
    float sum_exp = 0.0f;
    for (int i = 0; i < vocab_size; i++) { probs[i] = expf(logits[i] - max_val); sum_exp += probs[i]; }
    for (int i = 0; i < vocab_size; i++) probs[i] /= sum_exp;

    // 2. 排序 (降序)
    std::vector<int> indices(vocab_size);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int a, int b) { return probs[a] > probs[b]; });

    // 3. 找核
    float cumsum = 0.0f;
    int nucleus_size = 0;
    for (int i = 0; i < vocab_size; i++) {
        cumsum += probs[indices[i]];
        nucleus_size = i + 1;
        if (cumsum >= p) break;
    }

    // 4. 归一化
    float nucleus_sum = 0.0f;
    for (int i = 0; i < nucleus_size; i++) nucleus_sum += probs[indices[i]];

    // 5. 采样
    unsigned int s = seed;
    s = s * 1664525u + 1013904223u;
    float r = (float)(s >> 8) / (float)(1u << 24);
    float target = r * nucleus_sum;
    float acc = 0.0f;
    for (int i = 0; i < nucleus_size; i++) {
        acc += probs[indices[i]];
        if (acc >= target) return indices[i];
    }
    return indices[nucleus_size - 1];
}
