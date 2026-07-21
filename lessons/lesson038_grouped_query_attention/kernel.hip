#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现 Grouped Query Attention kernel
// 每个query head对应一个kv head: kv_head = q_head / (num_q_heads / num_kv_heads)
// scores = Q @ K^T * scale, weights = softmax(scores), output = weights @ V
__global__ void gqa_kernel(const float* Q, const float* K, const float* V, float* output,
                           int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    // int q_head = blockIdx.y;
    // int row = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row >= seq_len) return;
    //
    // int group_size = num_q_heads / num_kv_heads;
    // int kv_head = q_head / group_size;
    // float scale = 1.0f / sqrtf((float)head_dim);
    //
    // const float* q_ptr = Q + (q_head * seq_len + row) * head_dim;
    // const float* k_base = K + kv_head * seq_len * head_dim;
    // const float* v_base = V + kv_head * seq_len * head_dim;
    // float* out_ptr = output + (q_head * seq_len + row) * head_dim;
    //
    // // 计算 scores 并 softmax
    // // scores[s] = dot(q, k[s]) * scale
    // // 然后 output = sum_s softmax(scores)[s] * v[s]
}

void gqa_gpu(const float* d_Q, const float* d_K, const float* d_V, float* d_output,
             int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    // int bs = 64;
    // dim3 grid((seq_len + bs - 1) / bs, num_q_heads);
    // gqa_kernel<<<grid, bs>>>(d_Q, d_K, d_V, d_output,
    //     num_q_heads, num_kv_heads, seq_len, head_dim);
}
