#include <cfloat>

// CPU版本: 2D Max Pooling
void maxpool2d_cpu(const float* input, float* output,
                   int N, int C, int H, int W,
                   int kernel_size, int stride, int padding) {
    int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size) / stride + 1;
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
            for (int oh = 0; oh < out_H; oh++)
                for (int ow = 0; ow < out_W; ow++) {
                    int h_start = oh * stride - padding;
                    int w_start = ow * stride - padding;
                    float max_val = -FLT_MAX;
                    for (int kh = 0; kh < kernel_size; kh++)
                        for (int kw = 0; kw < kernel_size; kw++) {
                            int hi = h_start + kh, wi = w_start + kw;
                            if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                                float v = input[((n * C + c) * H + hi) * W + wi];
                                if (v > max_val) max_val = v;
                            }
                        }
                    output[((n * C + c) * out_H + oh) * out_W + ow] = max_val;
                }
}
