#include <hip/hip_runtime.h>

// TODO: 实现 vector_mul kernel
__global__ void vector_mul_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] * b[idx];
}

void vector_mul_gpu(const float* d_a, const float* d_b, float* d_c, int n) {
    // 每个Block 256个线程
    dim3 blockSize(256, 1); // 还是先要定义线程数，然后在定义block数也就是gridSize
    // 计算Grid大小
    dim3 gridSize((n + 255) / 256, 1);
    hipLaunchKernelGGL(vector_mul_kernel, gridSize, blockSize, 0, 0, d_a, d_b, d_c, n);
}
