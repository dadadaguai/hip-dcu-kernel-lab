int argmax_cpu(const float* x, int n) {
    int idx = 0;
    float max_val = x[0];
    for (int i = 1; i < n; i++) { if (x[i] > max_val) { max_val = x[i]; idx = i; } }
    return idx;
}
