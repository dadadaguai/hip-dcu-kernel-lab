#include <hip/hip_runtime.h>

__global__ void vector_copy_kernel(const float* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

void vector_copy_gpu(const float* d_src, float* d_dst, int n,
                     int block_size = 256) {
    int grid_size = (n + block_size - 1) / block_size;
    vector_copy_kernel<<<grid_size, block_size>>>(d_src, d_dst, n);
}
