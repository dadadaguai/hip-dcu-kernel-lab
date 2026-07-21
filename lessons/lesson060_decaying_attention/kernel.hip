#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现衰减因果注意力 (RetNet Retention)
// output[n] = Σ(m=0..n) γ^(n-m) * (Q[n]·K[m])/√d * V[m]
__global__ void decaying_attention_kernel(const float* Q, const float* K, const float* V,
                                          float* output, float gamma, int seq_len, int d_model) {
    // int n = blockIdx.x;
    // int d = blockIdx.y * blockDim.x + threadIdx.x;
    // if (n >= seq_len || d >= d_model) return;
    //
    // float scale = 1.0f / sqrtf((float)d_model);
    // float sum = 0.0f;
    //
    // for (int m = 0; m <= n; m++) {
    //     float dot = 0.0f;
    //     for (int k = 0; k < d_model; k++)
    //         dot += Q[n * d_model + k] * K[m * d_model + k];
    //     float weight = powf(gamma, (float)(n - m)) * dot * scale;
    //     sum += weight * V[m * d_model + d];
    // }
    // output[n * d_model + d] = sum;
}

void decaying_attention_gpu(const float* d_Q, const float* d_K, const float* d_V,
                            float* d_output, float gamma, int seq_len, int d_model) {
    // int bs = 64;
    // dim3 grid(seq_len, (d_model + bs - 1) / bs);
    // decaying_attention_kernel<<<grid, bs>>>(d_Q, d_K, d_V, d_output, gamma, seq_len, d_model);
}
