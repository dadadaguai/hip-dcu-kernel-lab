// BiasAdd: 对每个通道加偏置
// 简化: input[N*C*H*W], bias[C], output = input + bias (broadcast over spatial dims)
void biasadd_cpu(const float* input, const float* bias, float* output, int C, int spatial) {
    for (int c = 0; c < C; c++)
        for (int s = 0; s < spatial; s++)
            output[c * spatial + s] = input[c * spatial + s] + bias[c];
}
