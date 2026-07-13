void matrix_mul_elementwise_cpu(const float* a, const float* b, float* c, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) c[i] = a[i] * b[i];
}
