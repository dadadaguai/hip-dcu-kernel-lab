void batched_gemm_cpu(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    for (int b = 0; b < batch; b++) {
        const float* Ab = A + b * M * K;
        const float* Bb = B + b * K * N;
        float* Cb = C + b * M * N;
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) s += Ab[i*K+k] * Bb[k*N+j];
                Cb[i*N+j] = s;
            }
    }
}
