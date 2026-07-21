// CPU参考实现: 线性递推
void linear_recurrence_cpu(const float* a, const float* x, float* h, int B, int L) {
    for (int b = 0; b < B; b++) {
        h[b * L + 0] = x[b * L + 0];
        for (int t = 1; t < L; t++) {
            h[b * L + t] = a[b * L + t] * h[b * L + t - 1] + x[b * L + t];
        }
    }
}
