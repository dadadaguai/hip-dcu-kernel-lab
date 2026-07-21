#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现 Top-P 采样
// 步骤: softmax -> 排序 -> 累积概率 -> 采样

// 简单随机数生成器 (LCG)
__device__ unsigned int lcg_random(unsigned int* seed) {
    // *seed = *seed * 1664525u + 1013904223u;
    // return *seed;
    return 0;
}

__global__ void top_p_sampling_kernel(const float* logits, int* sampled_token,
                                      float p, unsigned int seed, int vocab_size) {
    // 单线程实现 (简化版，实际应并行化)
    // if (threadIdx.x != 0 || blockIdx.x != 0) return;
    //
    // // 1. Softmax
    // // 2. 排序 (降序)
    // // 3. 累积概率找核
    // // 4. 归一化
    // // 5. 采样
}

void top_p_sampling_gpu(const float* d_logits, int* d_sampled_token,
                        float p, unsigned int seed, int vocab_size) {
    // top_p_sampling_kernel<<<1, 1>>>(d_logits, d_sampled_token, p, seed, vocab_size);
}
