void gemv_cpu(const float* A, const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; i++) {
        float s = 0.0f;
        for (int j = 0; j < N; j++) s += A[i*N+j] * x[j];
        y[i] = s;
    }
}
