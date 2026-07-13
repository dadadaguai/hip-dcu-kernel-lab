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


void scatter_cpu(const float* src, float* dst, const int* indices, int n, int dst_size);
void scatter_gpu(const float* d_src, float* d_dst, const int* d_indices, int n, int dst_size);

int main() {
    std::cout << "=== Lesson 055: Scatter ===\n\n";
    const int DST_N = 1 << 16, N = 1 << 14;
    std::vector<float> h_src(N), h_dst_cpu(DST_N), h_dst_gpu(DST_N);
    std::vector<int> h_idx(N);
    for (int i = 0; i < N; i++) { h_src[i] = (float)(rand()%1000)/100.0f; h_idx[i] = rand() % DST_N; }

    scatter_cpu(h_src.data(), h_dst_cpu.data(), h_idx.data(), N, DST_N);

    float *d_src, *d_dst; int *d_idx;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_dst, DST_N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_idx, N*sizeof(int)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_idx, h_idx.data(), N*sizeof(int), hipMemcpyHostToDevice));
    scatter_gpu(d_src, d_dst, d_idx, N, DST_N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_dst_gpu.data(), d_dst, DST_N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_dst)); HIP_CHECK(hipFree(d_idx));

    bool pass = true;
    for (int i = 0; i < DST_N; i++) {
        if (std::abs(h_dst_cpu[i] - h_dst_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
