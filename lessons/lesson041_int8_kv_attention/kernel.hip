#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// TODO: 实现 INT8 KV Cache Attention kernel
// 1. 反量化: K_float[h,s,d] = K_int8[h,s,d] * k_scale[h,s]
// 2. scores = Q @ K_float^T / sqrt(head_dim)
// 3. weights = softmax(scores)
// 4. output = weights @ V_float
__global__ void int8_kv_attn_kernel(const float* Q, const int8_t* K_int8, const int8_t* V_int8,
                                    const float* k_scale, const float* v_scale, float* output,
                                    int num_heads, int seq_len, int head_dim) {
    // int h = blockIdx.y;
    // int d = blockIdx.x * blockDim.x + threadIdx.x;
    // if (d >= head_dim) return;
    //
    // float scale = 1.0f / sqrtf((float)head_dim);
    // const float* q_ptr = Q + h * head_dim;
    //
    // // 计算 scores 并找最大值
    // // 反量化K, 计算点积, softmax, 加权V
}

void int8_kv_attn_gpu(const float* d_Q, const int8_t* d_K, const int8_t* d_V,
                      const float* d_k_scale, const float* d_v_scale, float* d_output,
                      int num_heads, int seq_len, int head_dim) {
    // int bs = 64;
    // dim3 grid((head_dim + bs - 1) / bs, num_heads);
    // int8_kv_attn_kernel<<<grid, bs>>>(d_Q, d_K, d_V, d_k_scale, d_v_scale, d_output,
    //     num_heads, seq_len, head_dim);
}
