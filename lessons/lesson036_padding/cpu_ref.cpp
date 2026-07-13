void padding_cpu(const float* src, float* dst, int rows, int cols, int pad_top, int pad_left, int out_rows, int out_cols) {
    for (int i = 0; i < out_rows * out_cols; i++) dst[i] = 0.0f;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            dst[(r + pad_top) * out_cols + (c + pad_left)] = src[r * cols + c];
}
