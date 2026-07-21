#include <hip/hip_runtime.h>

// TODO: 实现颜色反转 kernel
// 图像以 RGBA 格式存储，每个像素4个 unsigned char
// 反转 R, G, B 通道 (255 - value)，Alpha 保持不变
__global__ void color_inversion_kernel(unsigned char* image, int width, int height) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total_pixels = width * height;
    // if (idx < total_pixels) {
    //     int base = idx * 4;
    //     image[base + 0] = 255 - image[base + 0]; // R
    //     image[base + 1] = 255 - image[base + 1]; // G
    //     image[base + 2] = 255 - image[base + 2]; // B
    //     // Alpha 不变
    // }
}

void color_inversion_gpu(unsigned char* d_image, int width, int height) {
    // int total_pixels = width * height;
    // int bs = 256, gs = (total_pixels + bs - 1) / bs;
    // color_inversion_kernel<<<gs, bs>>>(d_image, width, height);
}
