#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)


void matrix_copy_cpu(const float* src, float* dst, int rows, int cols);
void matrix_copy_gpu(const float* d_src, float* d_dst, int rows, int cols);

int main() {
    std::cout << "=== Lesson 028: Matrix Copy ===\n\n";
    const int R = 1024, C = 1024, N = R * C;
    std::vector<float> h_src(N), h_dst_cpu(N), h_dst_gpu(N);
    for (int i = 0; i < N; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    matrix_copy_cpu(h_src.data(), h_dst_cpu.data(), R, C);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    matrix_copy_gpu(d_src, d_dst, R, C);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_dst));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_dst_cpu[i] - h_dst_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
