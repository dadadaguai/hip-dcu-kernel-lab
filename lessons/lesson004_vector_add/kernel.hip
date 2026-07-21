#include <cstdio>
#include <hip/hip_runtime.h>

//=====================================
// GPU Kernel
//=====================================

__global__ void vector_add_kernel(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        d_c[idx] = d_a[idx] + d_b[idx];
    }
}

//=====================================
// GPU Interface
//=====================================

void vector_add_gpu(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int n)
{
    // 每个Block 256个线程
    dim3 blockSize(256, 1);

    // 计算Grid大小
    dim3 gridSize((n + 255) / 256, 1);

    // 启动Kernel
    vector_add_kernel<<<gridSize, blockSize>>>(
        d_a,
        d_b,
        d_c,
        n);

    // 检查Kernel启动是否成功
    hipError_t err = hipGetLastError();

    if (err != hipSuccess)
    {
        printf("Kernel Launch Error : %s\n",
               hipGetErrorString(err));
    }
}
