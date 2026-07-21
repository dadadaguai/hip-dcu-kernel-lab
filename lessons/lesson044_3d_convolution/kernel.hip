#include <hip/hip_runtime.h>

// TODO: 实现 3D卷积 kernel (valid模式，无填充)
__global__ void conv3d_kernel(const float* input, const float* kernel, float* output,
                              int in_d, int in_r, int in_c,
                              int k_d, int k_r, int k_c,
                              int out_d, int out_r, int out_c) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int total = out_d * out_r * out_c;
    // if (idx >= total) return;
    //
    // int oc = idx % out_c;
    // int or_ = (idx / out_c) % out_r;
    // int od = idx / (out_c * out_r);
    //
    // float sum = 0.0f;
    // for (int dd = 0; dd < k_d; dd++)
    //     for (int dr = 0; dr < k_r; dr++)
    //         for (int dc = 0; dc < k_c; dc++) {
    //             int ii = (od + dd) * in_r * in_c + (or_ + dr) * in_c + (oc + dc);
    //             int ki = dd * k_r * k_c + dr * k_c + dc;
    //             sum += input[ii] * kernel[ki];
    //         }
    // output[idx] = sum;
}

void conv3d_gpu(const float* d_input, const float* d_kernel, float* d_output,
                int in_d, int in_r, int in_c, int k_d, int k_r, int k_c) {
    // int out_d = in_d - k_d + 1;
    // int out_r = in_r - k_r + 1;
    // int out_c = in_c - k_c + 1;
    // int total = out_d * out_r * out_c;
    // int bs = 256;
    // int gs = (total + bs - 1) / bs;
    // conv3d_kernel<<<gs, bs>>>(d_input, d_kernel, d_output,
    //     in_d, in_r, in_c, k_d, k_r, k_c, out_d, out_r, out_c);
}
