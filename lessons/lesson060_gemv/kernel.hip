#include <hip/hip_runtime.h>

// TODO: 实现 GEMV kernel: y = A * x
// 每个线程块负责输出 y 的一个元素
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    // int row = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row < M) {
    //     float s = 0.0f;
    //     for (int j = 0; j < N; j++) s += A[row*N+j] * x[j];
    //     y[row] = s;
    // }
}

void gemv_gpu(const float* d_A, const float* d_x, float* d_y, int M, int N) {
    // int bs = 256, gs = (M + bs - 1) / bs;
    // gemv_kernel<<<gs, bs>>>(d_A, d_x, d_y, M, N);
}
