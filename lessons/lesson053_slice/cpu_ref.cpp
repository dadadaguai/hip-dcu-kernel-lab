// Slice: 提取子区间 [start, start+length)
void slice_cpu(const float* src, float* dst, int start, int length) {
    for (int i = 0; i < length; i++)
        dst[i] = src[start + i];
}
