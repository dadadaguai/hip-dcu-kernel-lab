#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

// CPU版本: INT8 量化矩阵乘法
void int8_matmul_cpu(const int8_t* A, const int8_t* B, int8_t* C,
                     int M, int N, int K,
                     float scale_A, float scale_B, float scale_C,
                     int zp_A, int zp_B, int zp_C) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) {
                acc += ((int32_t)A[i * K + k] - zp_A) * ((int32_t)B[k * N + j] - zp_B);
            }
            float val = (float)acc * scale_A * scale_B / scale_C;
            int result = (int)roundf(val) + zp_C;
            result = std::max(-128, std::min(127, result));
            C[i * N + j] = (int8_t)result;
        }
    }
}
