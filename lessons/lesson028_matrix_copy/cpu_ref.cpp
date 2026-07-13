void matrix_copy_cpu(const float* src, float* dst, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) dst[i] = src[i];
}
