// CPU版本: 归并两个已排序数组
void parallel_merge_cpu(const float* A, const float* B, float* C, int M, int N) {
    int i = 0, j = 0, k = 0;
    while (i < M && j < N) {
        if (A[i] <= B[j]) C[k++] = A[i++];
        else C[k++] = B[j++];
    }
    while (i < M) C[k++] = A[i++];
    while (j < N) C[k++] = B[j++];
}
