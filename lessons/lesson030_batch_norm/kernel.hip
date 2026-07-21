#include <hip/hip_runtime.h>

// TODO: 实现 Batch Normalization kernel
// 对每个特征通道j: 计算均值、方差，然后归一化
// y[i,j] = gamma[j] * (x[i,j] - mean[j]) / sqrt(var[j] + eps) + beta[j]
__global__ void batchnorm_kernel(const float* input, float* output,
                                 const float* gamma, const float* beta,
                                 int N, int C, float eps) {
    // int j = blockIdx.x * blockDim.x + threadIdx.x;
    // if (j < C) {
    //     // 计算均值
    //     float mean = 0.0f;
    //     for (int i = 0; i < N; i++) mean += input[i * C + j];
    //     mean /= (float)N;
    //     // 计算方差
    //     float var = 0.0f;
    //     for (int i = 0; i < N; i++) {
    //         float diff = input[i * C + j] - mean;
    //         var += diff * diff;
    //     }
    //     var /= (float)N;
    //     // 归一化
    //     float inv_std = rsqrtf(var + eps);
    //     for (int i = 0; i < N; i++) {
    //         output[i * C + j] = gamma[j] * (input[i * C + j] - mean) * inv_std + beta[j];
    //     }
    // }
}

void batchnorm_gpu(const float* d_input, float* d_output,
                   const float* d_gamma, const float* d_beta,
                   int N, int C, float eps) {
    // int bs = 256;
    // int gs = (C + bs - 1) / bs;
    // batchnorm_kernel<<<gs, bs>>>(d_input, d_output, d_gamma, d_beta, N, C, eps);
}
