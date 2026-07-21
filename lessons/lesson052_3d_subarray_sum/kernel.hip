#include <hip/hip_runtime.h>

// TODO: 实现3D子数组求和
__global__ void subarray_sum_3d_kernel(const int* input, long long* result,
                                       int M, int K,
                                       int S_DEP, int E_DEP, int S_ROW, int E_ROW,
                                       int S_COL, int E_COL, int sub_total) {
    // extern __shared__ long long sdata[];
    // int tid = threadIdx.x;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // int sub_M = E_ROW - S_ROW + 1;
    // int sub_K = E_COL - S_COL + 1;
    //
    // long long local_sum = 0;
    // for (int i = idx; i < sub_total; i += blockDim.x * gridDim.x) {
    //     int sc = i % sub_K;
    //     int sr = (i / sub_K) % sub_M;
    //     int sd = i / (sub_K * sub_M);
    //     int d = S_DEP + sd, r = S_ROW + sr, c = S_COL + sc;
    //     local_sum += input[(d * M + r) * K + c];
    // }
    // sdata[tid] = local_sum;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    // if (tid == 0) atomicAdd(result, sdata[0]);
}

void subarray_sum_3d_gpu(const int* d_input, long long* d_result,
                         int N, int M, int K,
                         int S_DEP, int E_DEP, int S_ROW, int E_ROW, int S_COL, int E_COL) {
    // int sub_total = (E_DEP - S_DEP + 1) * (E_ROW - S_ROW + 1) * (E_COL - S_COL + 1);
    // int bs = 256;
    // int gs = min((sub_total + bs - 1) / bs, 1024);
    // hipMemset(d_result, 0, sizeof(long long));
    // subarray_sum_3d_kernel<<<gs, bs, bs * sizeof(long long)>>>(
    //     d_input, d_result, M, K, S_DEP, E_DEP, S_ROW, E_ROW, S_COL, E_COL, sub_total);
}
