void rotate90_cpu(const float* src, float* dst, int rows, int cols) {
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            dst[c * rows + (rows - 1 - r)] = src[r * cols + c];
}
