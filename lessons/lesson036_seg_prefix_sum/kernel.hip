#include <hip/hip_runtime.h>

// TODO: 实现分段前缀和 kernel
// 每个段内计算排他前缀和 (exclusive scan)
// flags[i]=1 表示新段开始, output[i]=0
// flags[i]=0 表示继续, output[i] = output[i-1] + values[i-1]
__global__ void seg_prefix_sum_kernel(const float* values, const int* flags, float* output, int n) {
    // 简单实现: 单线程逐段扫描 (仅用于小数组验证)
    // 大数组需要并行分段scan算法
    // if (blockIdx.x == 0 && threadIdx.x == 0) {
    //     float running = 0.0f;
    //     for (int i = 0; i < n; i++) {
    //         if (flags[i] == 1) {
    //             output[i] = 0.0f;
    //             running = values[i];
    //         } else {
    //             output[i] = running;
    //             running += values[i];
    //         }
    //     }
    // }
}

void seg_prefix_sum_gpu(const float* d_values, const int* d_flags, float* d_output, int n) {
    // seg_prefix_sum_kernel<<<1, 1>>>(d_values, d_flags, d_output, n);
}
