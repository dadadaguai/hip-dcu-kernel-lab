#include <hip/hip_runtime.h>

// TODO: 实现 histogram kernel
__global__ void histogram_kernel(const float* x, int* hist, int n, int num_bins, float lo, float hi) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) {
    //     float bin_width = (hi - lo) / num_bins;
    //     int bin = (int)((x[idx] - lo) / bin_width);
    //     if (bin >= 0 && bin < num_bins) atomicAdd(&hist[bin], 1);
    // }
}

void histogram_gpu(const float* d_x, int* d_hist, int n, int num_bins, float lo, float hi) {
    // HIP_CHECK(hipMemset(d_hist, 0, num_bins * sizeof(int)));
    // int bs = 256, gs = (n + bs - 1) / bs;
    // histogram_kernel<<<gs, bs>>>(d_x, d_hist, n, num_bins, lo, hi);
}
