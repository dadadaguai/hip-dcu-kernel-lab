// CPU参考实现: 数组元素计数
int count_element_cpu(const int* input, int N, int k) {
    int count = 0;
    for (int i = 0; i < N; i++) {
        if (input[i] == k) count++;
    }
    return count;
}
