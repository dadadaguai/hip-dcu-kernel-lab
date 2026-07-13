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


void slice_cpu(const float* src, float* dst, int start, int length);
void slice_gpu(const float* d_src, float* d_dst, int start, int length);

int main() {
    std::cout << "=== Lesson 053: Slice ===\n\n";
    const int N = 1 << 20, START = 100000, LEN = 500000;
    std::vector<float> h_src(N), h_dst_cpu(LEN), h_dst_gpu(LEN);
    for (int i = 0; i < N; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    slice_cpu(h_src.data(), h_dst_cpu.data(), START, LEN);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, LEN*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    slice_gpu(d_src, d_dst, START, LEN);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, LEN*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_dst));

    bool pass = true;
    for (int i = 0; i < LEN; i++) {
        if (std::abs(h_dst_cpu[i] - h_dst_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
