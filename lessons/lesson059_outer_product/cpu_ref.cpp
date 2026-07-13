void outer_product_cpu(const float* x, const float* y, float* dst, int m, int n) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            dst[i * n + j] = x[i] * y[j];
}
