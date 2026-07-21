#include <hip/hip_runtime.h>

// TODO: 实现 Rainbow Table kernel
// 对数组执行 R 轮并行哈希
// 每轮: hash[i] = (hash[i] * 31 + i) % 1000000007
__global__ void rainbow_table_kernel(unsigned int* hash, int n, int rounds) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     for (int r = 0; r < rounds; r++) {
    //         hash[idx] = (hash[idx] * 31 + idx) % 1000000007;
    //     }
    // }
}

void rainbow_table_gpu(unsigned int* d_hash, int n, int rounds) {
    // int bs = 256, gs = (n + bs - 1) / bs;
    // rainbow_table_kernel<<<gs, bs>>>(d_hash, n, rounds);
}
