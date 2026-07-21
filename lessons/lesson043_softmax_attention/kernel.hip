#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现 Softmax Attention kernel
// Attention(Q,K,V) = softmax(QK^T / sqrt(d)) * V
// 每个线程块处理output的一行
__global__ void softmax_attention_kernel(const float* Q, const float* K, const float* V,
                                         float* output, int M, int N, int d) {
    // int row = blockIdx.x;
    // if (row >= M) return;
    //
    // extern __shared__ float shared[];
    // float* scores = shared; // size N
    //
    // float scale = 1.0f / sqrtf((float)d);
    //
    // // 计算 scores = Q[row] @ K^T * scale
    // for (int j = threadIdx.x; j < N; j += blockDim.x) {
    //     float dot = 0.0f;
    //     for (int k = 0; k < d; k++) {
    //         dot += Q[row * d + k] * K[j * d + k];
    //     }
    //     scores[j] = dot * scale;
    // }
    // __syncthreads();
    //
    // // 找最大值 (reduction)
    // // softmax归一化
    // // output[row] = weights @ V
}

void softmax_attention_gpu(const float* d_Q, const float* d_K, const float* d_V,
                           float* d_output, int M, int N, int d) {
    // int bs = 256;
    // int shared_mem = N * sizeof(float);
    // softmax_attention_kernel<<<M, bs, shared_mem>>>(d_Q, d_K, d_V, d_output, M, N, d);
}
