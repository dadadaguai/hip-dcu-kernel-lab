#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) \
do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(err) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

void dequant_cpu(const float* X, const float* S, float* Y, int M, int N, int T, int s_cols);
void dequant_gpu(const float* d_X, const float* d_S, float* d_Y, int M, int N, int T, int s_cols);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 035 : Weight Dequantization" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 64, N = 64, T = 16;
    const int s_rows = (M + T - 1) / T, s_cols = (N + T - 1) / T;
    std::vector<float> h_X(M * N), h_S(s_rows * s_cols);
    std::vector<float> h_cpu(M * N), h_gpu(M * N);

    for (int i = 0; i < M * N; i++) h_X[i] = (float)(rand() % 20 - 10);
    for (int i = 0; i < s_rows * s_cols; i++) h_S[i] = (float)(rand() % 100) / 50.0f;

    dequant_cpu(h_X.data(), h_S.data(), h_cpu.data(), M, N, T, s_cols);

    float *d_X, *d_S, *d_Y;
    HIP_CHECK(hipMalloc(&d_X, M * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_S, s_rows * s_cols * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_Y, M * N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_X, h_X.data(), M * N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_S, h_S.data(), s_rows * s_cols * sizeof(float), hipMemcpyHostToDevice));

    dequant_gpu(d_X, d_S, d_Y, M, N, T, s_cols);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_Y, M * N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-4f) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_S));
    HIP_CHECK(hipFree(d_Y));
    return pass ? 0 : 1;
}
