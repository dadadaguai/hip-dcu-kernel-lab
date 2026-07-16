#include <hip/hip_runtime.h>

// TODO: 实现 scale kernel
__global__ void scale_kernel(const float* x, float* y, float alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n) y[idx] = alpha*x[idx];
}

void scale_gpu(const float* d_x, float* d_y, float alpha, int n) {
    dim3 blockSize(256,1);
    dim3 gridSize((n+255)/256,1);
    hipLaunchKernelGGL(scale_kernel, gridSize, blockSize, 0, 0, d_x, d_y, alpha, n);
}
