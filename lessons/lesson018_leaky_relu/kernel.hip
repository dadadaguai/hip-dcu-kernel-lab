#include <hip/hip_runtime.h>

// TODO: 实现 Leaky ReLU 激活函数
// LeakyReLU(x) = x if x > 0 else alpha * x
__global__ void leaky_relu_kernel(const float* input, float* output, float alpha, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     float x = input[idx];
    //     output[idx] = x > 0.0f ? x : alpha * x;
    // }
}

void leaky_relu_gpu(const float* d_input, float* d_output, float alpha, int n) {
    // int bs = 256, gs = (n + bs - 1) / bs;
    // leaky_relu_kernel<<<gs, bs>>>(d_input, d_output, alpha, n);
}
