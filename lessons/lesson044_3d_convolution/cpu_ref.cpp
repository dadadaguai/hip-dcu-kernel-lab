// CPU版本: 3D卷积 (valid模式)
void conv3d_cpu(const float* input, const float* kernel, float* output,
                int in_d, int in_r, int in_c, int k_d, int k_r, int k_c) {
    int out_d = in_d - k_d + 1;
    int out_r = in_r - k_r + 1;
    int out_c = in_c - k_c + 1;
    for (int od = 0; od < out_d; od++)
        for (int or_ = 0; or_ < out_r; or_++)
            for (int oc = 0; oc < out_c; oc++) {
                float sum = 0.0f;
                for (int dd = 0; dd < k_d; dd++)
                    for (int dr = 0; dr < k_r; dr++)
                        for (int dc = 0; dc < k_c; dc++) {
                            int ii = (od + dd) * in_r * in_c + (or_ + dr) * in_c + (oc + dc);
                            int ki = dd * k_r * k_c + dr * k_c + dc;
                            sum += input[ii] * kernel[ki];
                        }
                output[od * out_r * out_c + or_ * out_c + oc] = sum;
            }
}
