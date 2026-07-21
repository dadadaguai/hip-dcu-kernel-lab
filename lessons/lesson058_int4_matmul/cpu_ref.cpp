#include <hip/hip_fp16.h>
#include <cstdint>

// CPU版本: INT4量化矩阵乘法
void int4_matmul_cpu(const __half* x, const uint8_t* w_q, const __half* scales,
                     __half* y, int M, int N, int K, int group_size) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k += 2) {
                int byte_idx = n * (K / 2) + k / 2;
                uint8_t packed = w_q[byte_idx];
                int w0 = (packed >> 4) - 8;
                int w1 = (packed & 0x0F) - 8;
                float scale0 = __half2float(scales[n * (K / group_size) + k / group_size]);
                float scale1 = __half2float(scales[n * (K / group_size) + (k+1) / group_size]);
                sum += __half2float(x[m * K + k]) * w0 * scale0;
                sum += __half2float(x[m * K + k + 1]) * w1 * scale1;
            }
            y[m * N + n] = __float2half(sum);
        }
    }
}
