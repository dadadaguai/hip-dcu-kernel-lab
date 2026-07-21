#include <hip/hip_runtime.h>

// TODO: 实现2D子数组求和 kernel
// 计算 input[S_ROW..E_ROW][S_COL..E_COL] 的元素之和
// 使用并行归约 + atomicAdd
__global__ void subarray_sum_2d_kernel(const int* input, int* output,
                                       int M, int s_row, int e_row, int s_col, int e_col) {
    // extern __shared__ int sdata[];
    // int tid = threadIdx.x;
    // int sub_rows = e_row - s_row + 1;
    // int sub_cols = e_col - s_col + 1;
    // int total = sub_rows * sub_cols;
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //
    // int val = 0;
    // if (idx < total) {
    //     int r = idx / sub_cols;
    //     int c = idx % sub_cols;
    //     val = input[(s_row + r) * M + (s_col + c)];
    // }
    // sdata[tid] = val;
    // __syncthreads();
    //
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) sdata[tid] += sdata[tid + s];
    //     __syncthreads();
    // }
    //
    // if (tid == 0) atomicAdd(output, sdata[0]);
}

void subarray_sum_2d_gpu(const int* d_input, int* d_output,
                         int M, int s_row, int e_row, int s_col, int e_col) {
    // hipMemset(d_output, 0, sizeof(int));
    // int total = (e_row - s_row + 1) * (e_col - s_col + 1);
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // subarray_sum_2d_kernel<<<gs, bs, bs * sizeof(int)>>>(d_input, d_output, M, s_row, e_row, s_col, e_col);
}
