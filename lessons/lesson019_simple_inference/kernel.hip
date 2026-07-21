#include <hip/hip_runtime.h>
#include <cmath>

// TODO: 实现简单推理 kernel
// 模拟一个简单的两层神经网络: output = ReLU(input * W1 + b1) * W2 + b2
__global__ void simple_inference_kernel(const float* input, const float* W1, const float* b1,
                                         const float* W2, const float* b2,
                                         float* output, int batch, int hidden, int out_dim) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < batch * out_dim) {
    //     int b = idx / out_dim;
    //     int o = idx % out_dim;
    //     float sum = b2[o];
    //     for (int h = 0; h < hidden; h++) {
    //         float h_val = b1[h];
    //         for (int i = 0; i < hidden; i++) {
    //             h_val += input[b * hidden + i] * W1[i * hidden + h];
    //         }
    //         h_val = fmaxf(0.0f, h_val); // ReLU
    //         sum += h_val * W2[h * out_dim + o];
    //     }
    //     output[idx] = sum;
    // }
}

void simple_inference_gpu(const float* d_input, const float* d_W1, const float* d_b1,
                          const float* d_W2, const float* d_b2,
                          float* d_output, int batch, int hidden, int out_dim) {
    // int total = batch * out_dim;
    // int bs = 256, gs = (total + bs - 1) / bs;
    // simple_inference_kernel<<<gs, bs>>>(d_input, d_W1, d_b1, d_W2, d_b2, d_output, batch, hidden, out_dim);
}
