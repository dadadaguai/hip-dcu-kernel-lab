#include <vector>

// CPU版本: 2D Convolution (valid模式)
void conv2d_cpu(const float* input, const float* kernel, float* output,
                int input_rows, int input_cols,
                int kernel_rows, int kernel_cols,
                int output_rows, int output_cols) {
    for (int i = 0; i < output_rows; i++) {
        for (int j = 0; j < output_cols; j++) {
            float sum = 0.0f;
            for (int m = 0; m < kernel_rows; m++) {
                for (int n = 0; n < kernel_cols; n++) {
                    sum += input[(i + m) * input_cols + (j + n)] * kernel[m * kernel_cols + n];
                }
            }
            output[i * output_cols + j] = sum;
        }
    }
}
