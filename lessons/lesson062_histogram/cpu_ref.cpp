#include <cstring>

// CPU参考实现: 直方图计算
void histogram_cpu(const int* input, int* histogram, int N, int num_bins) {
    memset(histogram, 0, num_bins * sizeof(int));
    for (int i = 0; i < N; i++) {
        histogram[input[i]]++;
    }
}
