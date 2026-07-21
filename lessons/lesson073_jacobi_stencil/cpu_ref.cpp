// CPU参考实现: 2D雅可比模板
void jacobi_cpu(const float* input, float* output, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int idx = i * cols + j;
            // 边界处理
            if (i == 0 || i == rows - 1 || j == 0 || j == cols - 1) {
                output[idx] = input[idx];
            } else {
                float top = input[(i - 1) * cols + j];
                float bottom = input[(i + 1) * cols + j];
                float left = input[i * cols + (j - 1)];
                float right = input[i * cols + (j + 1)];
                output[idx] = 0.25f * (top + bottom + left + right);
            }
        }
    }
}
