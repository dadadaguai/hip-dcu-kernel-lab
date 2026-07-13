void gather_cpu(const float* src, float* dst, const int* indices, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = src[indices[i]];
}
