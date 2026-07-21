#include <hip/hip_runtime.h>
#include <cmath>
#include <cfloat>

// TODO: 实现 MoE Top-K Gating kernel
// 每个线程块处理一个token的行
__global__ void moe_topk_gating_kernel(const float* logits, float* topk_weights,
                                       int* topk_indices, int M, int E, int k) {
    // int row = blockIdx.x;
    // if (row >= M) return;
    //
    // const float* row_logits = logits + row * E;
    //
    // // 找top-k (简单选择排序)
    // for (int ki = 0; ki < k; ki++) {
    //     float max_val = -FLT_MAX;
    //     int max_idx = -1;
    //     for (int e = 0; e < E; e++) {
    //         bool used = false;
    //         for (int prev = 0; prev < ki; prev++)
    //             if (topk_indices[row * k + prev] == e) { used = true; break; }
    //         if (!used && row_logits[e] > max_val) {
    //             max_val = row_logits[e];
    //             max_idx = e;
    //         }
    //     }
    //     topk_indices[row * k + ki] = max_idx;
    // }
    //
    // // Softmax on top-k values
    // float max_v = row_logits[topk_indices[row * k]];
    // for (int ki = 1; ki < k; ki++)
    //     max_v = fmaxf(max_v, row_logits[topk_indices[row * k + ki]]);
    // float sum_exp = 0.0f;
    // for (int ki = 0; ki < k; ki++) {
    //     topk_weights[row * k + ki] = expf(row_logits[topk_indices[row * k + ki]] - max_v);
    //     sum_exp += topk_weights[row * k + ki];
    // }
    // for (int ki = 0; ki < k; ki++) topk_weights[row * k + ki] /= sum_exp;
}

void moe_topk_gating_gpu(const float* d_logits, float* d_topk_weights,
                         int* d_topk_indices, int M, int E, int k) {
    // moe_topk_gating_kernel<<<M, 1>>>(d_logits, d_topk_weights, d_topk_indices, M, E, k);
}
