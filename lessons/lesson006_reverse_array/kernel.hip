#include <hip/hip_runtime.h>

// TODO: 实现数组反转 kernel (in-place)
__global__ void reverse_array_kernel(float* input, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n / 2) {
    //     float temp = input[idx];
    //     input[idx] = input[n - 1 - idx];
    //     input[n - 1 - idx] = temp;
    // }
}

void reverse_array_gpu(float* d_input, int n) {
    // int bs = 256, gs = (n / 2 + bs - 1) / bs;
    // reverse_array_kernel<<<gs, bs>>>(d_input, n);
}
