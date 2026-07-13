#include <hip/hip_runtime.h>

// TODO: 实现 slice kernel
__global__ void slice_kernel(const float* src, float* dst, int start, int length) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < length) dst[idx] = src[start + idx];
}

void slice_gpu(const float* d_src, float* d_dst, int start, int length) {
    int bs = 256, gs = (length + bs - 1) / bs;
    // slice_kernel<<<gs, bs>>>(d_src, d_dst, start, length);
}
