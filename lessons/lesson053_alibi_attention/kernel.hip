#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现 ALiBi Attention kernel
// Attention = softmax(QK^T/sqrt(d) + alpha*(i-j)) * V
__global__ void alibi_attention_kernel(const float* Q, const float* K, const float* V,
                                       float* output, float alpha, int M, int N, int d) {
    // int row = blockIdx.x;
    // if (row >= M) return;
    //
    // extern __shared__ float scores[];
    // float scale = 1.0f / sqrtf((float)d);
    //
    // // 计算 scores = Q[row] @ K^T * scale + alpha * (row - j)
    // for (int j = threadIdx.x; j < N; j += blockDim.x) {
    //     float dot = 0.0f;
    //     for (int k = 0; k < d; k++)
    //         dot += Q[row * d + k] * K[j * d + k];
    //     scores[j] = dot * scale + alpha * (float)(row - j);
    // }
    // __syncthreads();
    //
    // // softmax + 加权V
    // // 找最大值, 归一化, 计算output
}

void alibi_attention_gpu(const float* d_Q, const float* d_K, const float* d_V,
                         float* d_output, float alpha, int M, int N, int d) {
    // int bs = 256;
    // int shared_mem = N * sizeof(float);
    // alibi_attention_kernel<<<M, bs, shared_mem>>>(d_Q, d_K, d_V, d_output, alpha, M, N, d);
}
