#include <hip/hip_runtime.h>

// TODO: 实现因果深度可分离1D卷积 kernel
// output[b,l,d] = bias[d] + sum_k weight[d,k] * x[b, l-k, d]  (l-k<0 视为0)
// 张量布局: channels-last, x[b,l,d] at offset b*L*D + l*D + d
__global__ void causal_conv1d_kernel(const float* x, const float* weight, const float* bias,
                                     float* output, int B, int L, int D, int K) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = B * L * D;
    // if (idx < total) {
    //     int d = idx % D;
    //     int l = (idx / D) % L;
    //     int b = idx / (L * D);
    //     float val = bias[d];
    //     for (int k = 0; k < K; k++) {
    //         int pos = l - k;
    //         if (pos >= 0) {
    //             val += weight[d * K + k] * x[b * L * D + pos * D + d];
    //         }
    //     }
    //     output[idx] = val;
    // }
}

void causal_conv1d_gpu(const float* d_x, const float* d_weight, const float* d_bias,
                       float* d_output, int B, int L, int D, int K) {
    // int total = B * L * D;
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // causal_conv1d_kernel<<<gs, bs>>>(d_x, d_weight, d_bias, d_output, B, L, D, K);
}
