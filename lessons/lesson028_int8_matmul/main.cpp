#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstdint>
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

void int8_matmul_cpu(const int8_t* A, const int8_t* B, int8_t* C,
                     int M, int N, int K,
                     float scale_A, float scale_B, float scale_C,
                     int zp_A, int zp_B, int zp_C);
void int8_matmul_gpu(const int8_t* d_A, const int8_t* d_B, int8_t* d_C,
                     int M, int N, int K,
                     float scale_A, float scale_B, float scale_C,
                     int zp_A, int zp_B, int zp_C);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 028 : INT8 MatMul" << std::endl;
    std::cout << "==============================" << std::endl;

    const int M = 32, N = 32, K = 32;
    const float sA = 0.1f, sB = 0.2f, sC = 0.05f;
    const int zpA = 0, zpB = 0, zpC = 0;

    std::vector<int8_t> h_A(M * K), h_B(K * N), h_C_cpu(M * N), h_C_gpu(M * N);
    for (int i = 0; i < M * K; i++) h_A[i] = (int8_t)(rand() % 20 - 10);
    for (int i = 0; i < K * N; i++) h_B[i] = (int8_t)(rand() % 20 - 10);

    int8_matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K, sA, sB, sC, zpA, zpB, zpC);

    int8_t *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(int8_t)));
    HIP_CHECK(hipMalloc(&d_B, K * N * sizeof(int8_t)));
    HIP_CHECK(hipMalloc(&d_C, M * N * sizeof(int8_t)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(int8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), K * N * sizeof(int8_t), hipMemcpyHostToDevice));

    int8_matmul_gpu(d_A, d_B, d_C, M, N, K, sA, sB, sC, zpA, zpB, zpC);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, M * N * sizeof(int8_t), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < M * N; i++) {
        if (h_C_cpu[i] != h_C_gpu[i]) {
            std::cout << "Mismatch at index " << i << ": cpu=" << (int)h_C_cpu[i]
                      << " gpu=" << (int)h_C_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return pass ? 0 : 1;
}
