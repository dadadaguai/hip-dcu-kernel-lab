# 问题
## 问题一
=== Lesson 006: Vector Mul ===

0: cpu 33.9338 gpu 0

=== FAIL ===
已解决：
void vector_mul_gpu(const float* d_a, const float* d_b, float* d_c, int n) {
    // 每个Block 256个线程
    dim3 blockSize(256, 1); // 还是先要定义线程数，然后在定义block数也就是gridSize
    // 计算Grid大小
    dim3 gridSize((n + 255) / 256, 1);
    hipLaunchKernelGGL(vector_mul_kernel, blockSize, gridSize, 0, 0, d_a, d_b, d_c, n);
}
问题在于hipLaunchKernelGGL(vector_mul_kernel, blockSize, gridSize, 0, 0, d_a, d_b, d_c, n);中的顺序写反了
应该先是gridSize，再写blockSize。