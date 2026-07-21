// CPU参考实现: 子数组求和
long long subarray_sum_cpu(const int* input, int N, int S, int E) {
    long long sum = 0;
    for (int i = S; i <= E; i++) {
        sum += input[i];
    }
    return sum;
}
