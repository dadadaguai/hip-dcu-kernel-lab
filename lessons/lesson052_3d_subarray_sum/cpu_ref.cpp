// CPU版本: 3D子数组求和
long long subarray_sum_3d_cpu(const int* input, int N, int M, int K,
                              int S_DEP, int E_DEP, int S_ROW, int E_ROW,
                              int S_COL, int E_COL) {
    long long sum = 0;
    for (int d = S_DEP; d <= E_DEP; d++)
        for (int r = S_ROW; r <= E_ROW; r++)
            for (int c = S_COL; c <= E_COL; c++)
                sum += input[(d * M + r) * K + c];
    return sum;
}
