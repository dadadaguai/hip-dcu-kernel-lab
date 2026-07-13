#include <cfloat>
// MaxPool 2D: kernel_size=2, stride=2
void maxpool_cpu(const float* input, float* output, int C, int H, int W) {
    int oH = H / 2, oW = W / 2;
    for (int c = 0; c < C; c++)
        for (int oh = 0; oh < oH; oh++)
            for (int ow = 0; ow < oW; ow++) {
                float m = -FLT_MAX;
                for (int kh = 0; kh < 2; kh++)
                    for (int kw = 0; kw < 2; kw++) {
                        int ih = oh*2+kh, iw = ow*2+kw;
                        float v = input[c*H*W + ih*W + iw];
                        if (v > m) m = v;
                    }
                output[c*oH*oW + oh*oW + ow] = m;
            }
}
