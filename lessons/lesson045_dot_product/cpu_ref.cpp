// CPU版本: 点积
float dot_product_cpu(const float* A, const float* B, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += A[i] * B[i];
    }
    return sum;
}
