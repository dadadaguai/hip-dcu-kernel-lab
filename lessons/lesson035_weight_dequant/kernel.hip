#include <hip/hip_runtime.h>

// TODO: 实现权重反量化 kernel
// Y[i,j] = X[i,j] * S[i/T, j/T]
__global__ void dequant_kernel(const float* X, const float* S, float* Y,
                               int M, int N, int T, int s_cols) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < M * N) {
    //     int i = idx / N;
    //     int j = idx % N;
    //     int s_row = i / T;
    //     int s_col = j / T;
    //     Y[idx] = X[idx] * S[s_row * s_cols + s_col];
    // }
}

void dequant_gpu(const float* d_X, const float* d_S, float* d_Y,
                 int M, int N, int T, int s_cols) {
    // int total = M * N;
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // dequant_kernel<<<gs, bs>>>(d_X, d_S, d_Y, M, N, T, s_cols);
}
