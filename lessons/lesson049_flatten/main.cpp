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


void flatten_cpu(const float* src, float* dst, int n);
void flatten_gpu(const float* d_src, float* d_dst, int n);

int main() {
    std::cout << "=== Lesson 049: Flatten ===\n\n";
    const int N = 1 << 20;
    std::vector<float> h_src(N), h_dst_cpu(N), h_dst_gpu(N);
    for (int i = 0; i < N; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    flatten_cpu(h_src.data(), h_dst_cpu.data(), N);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    flatten_gpu(d_src, d_dst, N);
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
