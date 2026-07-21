#include <hip/hip_runtime.h>

// TODO: 实现 Sigmoid kernel
// 对输入向量逐元素应用 sigmoid 激活函数
// sigmoid(x) = 1 / (1 + exp(-x))
__global__ void sigmoid_kernel(const float* input, float* output, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    // }
}

void sigmoid_gpu(const float* d_input, float* d_output, int n) {
    // int bs = 256;
    // int gs = (n + bs - 1) / bs;
    // sigmoid_kernel<<<gs, bs>>>(d_input, d_output, n);
}
