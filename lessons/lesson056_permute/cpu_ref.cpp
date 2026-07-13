// Permute: 维度交换 (简化为 2D 情况，等同于 transpose)
void permute_cpu(const float* src, float* dst, int rows, int cols) {
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            dst[c * rows + r] = src[r * cols + c];
}
