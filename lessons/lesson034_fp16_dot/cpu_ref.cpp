#include <vector>
#include <hip/hip_fp16.h>

// CPU版本: FP16 点积 (FP32累加)
half fp16_dot_cpu(const half* A, const half* B, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += __half2float(A[i]) * __half2float(B[i]);
    }
    return __float2half(sum);
}
