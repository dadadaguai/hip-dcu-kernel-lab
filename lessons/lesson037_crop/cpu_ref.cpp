void crop_cpu(const float* src, float* dst, int src_rows, int src_cols, int crop_top, int crop_left, int out_rows, int out_cols) {
    for (int r = 0; r < out_rows; r++)
        for (int c = 0; c < out_cols; c++)
            dst[r * out_cols + c] = src[(r + crop_top) * src_cols + (c + crop_left)];
}
