#include <hip/hip_runtime.h>

// TODO: 实现 ReLU 激活函数: output = max(0, input)
__global__ void relu_kernel(const float* input, float* output, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     output[idx] = fmaxf(0.0f, input[idx]);
    // }
}

void relu_gpu(const float* d_input, float* d_output, int n) {
    // int bs = 256, gs = (n + bs - 1) / bs;
    // relu_kernel<<<gs, bs>>>(d_input, d_output, n);
}
