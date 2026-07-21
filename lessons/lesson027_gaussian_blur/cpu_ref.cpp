#include <vector>

// CPU版本: Gaussian Blur (零填充)
void gaussian_blur_cpu(const float* input, const float* kernel, float* output,
                       int rows, int cols, int k_rows, int k_cols) {
    int kh = k_rows / 2, kw = k_cols / 2;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float sum = 0.0f;
            for (int m = 0; m < k_rows; m++) {
                for (int n = 0; n < k_cols; n++) {
                    int ir = i + m - kh;
                    int ic = j + n - kw;
                    if (ir >= 0 && ir < rows && ic >= 0 && ic < cols) {
                        sum += input[ir * cols + ic] * kernel[m * k_cols + n];
                    }
                }
            }
            output[i * cols + j] = sum;
        }
    }
}
