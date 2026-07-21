// CPU版本: 统计3D数组中等于p的元素个数
int count_3d_cpu(const int* input, int N, int M, int K, int p) {
    int count = 0;
    int total = N * M * K;
    for (int i = 0; i < total; i++) {
        if (input[i] == p) count++;
    }
    return count;
}
