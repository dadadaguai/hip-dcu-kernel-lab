#include <hip/hip_runtime.h>

// TODO: 实现 RGB to Grayscale kernel
// 将RGB图像转换为灰度图像
// 公式: gray = 0.299 * R + 0.587 * G + 0.114 * B
// input: RGB图像数据 (height * width * 3 个元素, R,G,B,R,G,B,...)
// output: 灰度图像数据 (height * width 个元素)
__global__ void rgb_to_grayscale_kernel(const float* input, float* output, int num_pixels) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < num_pixels) {
    //     float r = input[idx * 3 + 0];
    //     float g = input[idx * 3 + 1];
    //     float b = input[idx * 3 + 2];
    //     output[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
    // }
}

void rgb_to_grayscale_gpu(const float* d_input, float* d_output, int num_pixels) {
    // int bs = 256;
    // int gs = (num_pixels + bs - 1) / bs;
    // rgb_to_grayscale_kernel<<<gs, bs>>>(d_input, d_output, num_pixels);
}
