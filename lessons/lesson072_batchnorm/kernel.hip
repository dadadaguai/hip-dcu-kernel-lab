#include <hip/hip_runtime.h>

// TODO: 实现 BatchNorm kernel
// 批归一化: y = (x - mean) / sqrt(var + eps) * gamma + beta

__global__ void batchnorm_kernel(/* TODO: 参数 */) {
    // TODO: Kernel 实现
}

void batchnorm_gpu(/* TODO: 参数 */) {
    // TODO: 配置 grid/block 并启动 kernel
}
