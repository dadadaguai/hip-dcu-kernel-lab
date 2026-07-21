#include <hip/hip_runtime.h>

// TODO: 实现 OLS 回归
// 步骤: 1. 计算 XtX = X^T * X (p×p)
//       2. 计算 Xty = X^T * y (p×1)
//       3. 求解 XtX * beta = Xty (高斯消元)

// 矩阵乘法 kernel: C = A^T * B (A: n×m, B: n×k, C: m×k)
__global__ void matmul_AtB_kernel(const float* A, const float* B, float* C, int n, int m, int k) {
    // int row = blockIdx.y * blockDim.y + threadIdx.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;
    // if (row >= m || col >= k) return;
    // float sum = 0.0f;
    // for (int i = 0; i < n; i++) sum += A[i * m + row] * B[i * k + col];
    // C[row * k + col] = sum;
}

// 高斯消元求解线性方程组 (在CPU或单线程GPU上执行)
__global__ void gaussian_elimination_kernel(float* A, float* b, float* x, int n) {
    // 单线程实现高斯消元
    // if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // for (int col = 0; col < n; col++) {
    //     // 找主元
    //     // 消元
    //     // 回代
    // }
}

void ols_gpu(const float* d_X, const float* d_y, float* d_beta, int n_samples, int n_features) {
    // int p = n_features;
    // float *d_XtX, *d_Xty;
    // hipMalloc(&d_XtX, p * p * sizeof(float));
    // hipMalloc(&d_Xty, p * sizeof(float));
    //
    // dim3 block(16, 16);
    // dim3 grid1((p + 15) / 16, (p + 15) / 16);
    // matmul_AtB_kernel<<<grid1, block>>>(d_X, d_X, d_XtX, n_samples, p, p);
    //
    // dim3 grid2((p + 15) / 16, 1);
    // matmul_AtB_kernel<<<grid2, block>>>(d_X, d_y, d_Xty, n_samples, p, 1);
    //
    // gaussian_elimination_kernel<<<1, 1>>>(d_XtX, d_Xty, d_beta, p);
    //
    // hipFree(d_XtX);
    // hipFree(d_Xty);
}
