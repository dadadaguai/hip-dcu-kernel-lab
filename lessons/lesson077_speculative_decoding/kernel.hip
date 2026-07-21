#include <hip/hip_runtime.h>

// TODO: 实现推测解码验证
// 每个block处理一个序列b
__global__ void speculative_decoding_kernel(
    const int* draft_tokens,      // [B, T]
    const float* draft_probs,     // [B, T, V]
    const float* target_probs,    // [B, T, V]
    const float* uniform_samples, // [B, T+1]
    int* output_tokens,           // [B, T+1]
    int B, int T, int V) {

    // int b = blockIdx.x;
    // if (b >= B) return;
    //
    // // 初始化输出为0
    // for (int i = threadIdx.x; i <= T; i += blockDim.x)
    //     output_tokens[b * (T + 1) + i] = 0;
    // __syncthreads();
    //
    // // 单线程处理验证逻辑（顺序依赖）
    // if (threadIdx.x == 0) {
    //     int accepted = 0;
    //     for (int i = 0; i < T; i++) {
    //         int t_i = draft_tokens[b * T + i];
    //         float p_i = draft_probs[b * T * V + i * V + t_i];
    //         float q_i = target_probs[b * T * V + i * V + t_i];
    //         float alpha = fminf(1.0f, q_i / p_i);
    //         float u_i = uniform_samples[b * (T + 1) + i];
    //
    //         if (u_i < alpha) {
    //             output_tokens[b * (T + 1) + i] = t_i;
    //             accepted++;
    //         } else {
    //             // 拒绝，从调整分布重采样
    //             float r = uniform_samples[b * (T + 1) + T];
    //             // 计算adj分布并采样...
    //             break;
    //         }
    //     }
    //     // 如果全部接受，采样奖励token
    // }
}

void speculative_decoding_gpu(
    const int* d_draft_tokens, const float* d_draft_probs, const float* d_target_probs,
    const float* d_uniform_samples, int* d_output_tokens, int B, int T, int V) {
    // speculative_decoding_kernel<<<B, 256>>>(
    //     d_draft_tokens, d_draft_probs, d_target_probs,
    //     d_uniform_samples, d_output_tokens, B, T, V);
}
