#include <hip/hip_runtime.h>

// TODO: 实现并行归并
// 策略: 每个线程负责输出数组的一个位置
// 使用二分查找确定该位置来自A还是B

// 在已排序数组中找upper_bound
__device__ int upper_bound(const float* arr, int n, float val) {
    // int lo = 0, hi = n;
    // while (lo < hi) {
    //     int mid = (lo + hi) / 2;
    //     if (arr[mid] <= val) lo = mid + 1;
    //     else hi = mid;
    // }
    // return lo;
    return 0;
}

__global__ void parallel_merge_kernel(const float* A, const float* B, float* C, int M, int N) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = M + N;
    // if (idx >= total) return;
    //
    // // 二分查找: 找A中有多少元素应该在C[idx]之前
    // int lo = max(0, idx - N), hi = min(idx, M);
    // while (lo < hi) {
    //     int mid = (lo + hi) / 2;
    //     int j = idx - mid;
    //     if (j > 0 && mid < M && B[j-1] > A[mid]) lo = mid + 1;
    //     else if (mid > 0 && j < N && A[mid-1] > B[j]) hi = mid;
    //     else { lo = mid; break; }
    // }
    // int i = lo, j = idx - i;
    // if (i < M && (j == 0 || A[i] <= B[j-1] || j >= N)) C[idx] = A[i];
    // else C[idx] = B[j > 0 ? j-1 : 0];
}

void parallel_merge_gpu(const float* d_A, const float* d_B, float* d_C, int M, int N) {
    // int total = M + N;
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // parallel_merge_kernel<<<gs, bs>>>(d_A, d_B, d_C, M, N);
}
