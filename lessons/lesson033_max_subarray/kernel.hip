#include <hip/hip_runtime.h>

// TODO: 实现最大子数组和 kernel
// 计算所有长度为 window_size 的连续子数组的和，取最大值
// 提示: 每个线程计算一个窗口的和，然后用 atomicMax 或归约取最大值
__global__ void max_subarray_kernel(const int* input, int* output, int n, int window_size) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int num_windows = n - window_size + 1;
    //
    // if (idx < num_windows) {
    //     int sum = 0;
    //     for (int i = 0; i < window_size; i++) {
    //         sum += input[idx + i];
    //     }
    //     atomicMax(output, sum);
    // }
}

void max_subarray_gpu(const int* d_input, int* d_output, int n, int window_size) {
    // 初始化output为极小值
    // int init_val = -2147483647;
    // hipMemcpy(d_output, &init_val, sizeof(int), hipMemcpyHostToDevice);
    // int num_windows = n - window_size + 1;
    // int bs = 256;
    // int gs = (num_windows + bs - 1) / bs;
    // max_subarray_kernel<<<gs, bs>>>(d_input, d_output, n, window_size);
}
