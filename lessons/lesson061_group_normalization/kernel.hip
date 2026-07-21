#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现组归一化 (Group Normalization)
// 对每个(batch, group)对计算均值和方差，归一化后缩放偏移
__global__ void group_norm_kernel(const float* X, float* Y, const float* gamma, const float* beta,
                                  int N, int C, int H, int W, int G, float eps) {
    // int idx = blockIdx.x;  // 每个block处理一个(n, g)对
    // int n = idx / G;
    // int g = idx % G;
    // if (n >= N) return;
    //
    // int channels_per_group = C / G;
    // int group_size = channels_per_group * H * W;
    // int c_start = g * channels_per_group;
    //
    // // 第一步: 计算均值 (使用block内归约)
    // float local_sum = 0.0f;
    // for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
    //     int c_local = i / (H * W);
    //     int hw = i % (H * W);
    //     int c = c_start + c_local;
    //     local_sum += X[((n * C + c) * H + hw / W) * W + hw % W];
    // }
    // // ... shared memory reduction for mean ...
    //
    // // 第二步: 计算方差
    // // ... similar reduction for variance ...
    //
    // // 第三步: 归一化 + 缩放偏移
    // // for each element: Y = gamma[c] * (x - mean) / sqrt(var + eps) + beta[c]
}

void group_norm_gpu(const float* d_X, float* d_Y, const float* d_gamma, const float* d_beta,
                    int N, int C, int H, int W, int G, float eps) {
    // int num_groups = N * G;
    // int block_size = 256;
    // group_norm_kernel<<<num_groups, block_size>>>(d_X, d_Y, d_gamma, d_beta, N, C, H, W, G, eps);
}
