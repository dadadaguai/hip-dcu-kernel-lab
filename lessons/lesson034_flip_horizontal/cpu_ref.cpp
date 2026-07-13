void flip_h_cpu(const float* src, float* dst, int rows, int cols) {
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            dst[r * cols + (cols - 1 - c)] = src[r * cols + c];
}
