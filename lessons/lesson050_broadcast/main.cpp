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


void broadcast_cpu(const float* src, float* dst, int k, int repeat);
void broadcast_gpu(const float* d_src, float* d_dst, int k, int repeat);

int main() {
    std::cout << "=== Lesson 050: Broadcast ===\n\n";
    const int K = 1024, REPEAT = 1024, N = K * REPEAT;
    std::vector<float> h_src(K), h_dst_cpu(N), h_dst_gpu(N);
    for (int i = 0; i < K; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    broadcast_cpu(h_src.data(), h_dst_cpu.data(), K, REPEAT);

    float *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, K*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), K*sizeof(float), hipMemcpyHostToDevice));
    broadcast_gpu(d_src, d_dst, K, REPEAT);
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
