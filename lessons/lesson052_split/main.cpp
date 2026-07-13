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


void split_cpu(const float* src, float* a, float* b, int na, int nb);
void split_gpu(const float* d_src, float* d_a, float* d_b, int na, int nb);

int main() {
    std::cout << "=== Lesson 052: Split ===\n\n";
    const int NA = 500000, NB = 500000, N = NA + NB;
    std::vector<float> h_src(N), h_a_cpu(NA), h_b_cpu(NB), h_a_gpu(NA), h_b_gpu(NB);
    for (int i = 0; i < N; i++) h_src[i] = (float)(rand()%1000)/100.0f;

    split_cpu(h_src.data(), h_a_cpu.data(), h_b_cpu.data(), NA, NB);

    float *d_src, *d_a, *d_b;
    HIP_CHECK(hipMalloc(&d_src, N*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_a, NA*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, NB*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), N*sizeof(float), hipMemcpyHostToDevice));
    split_gpu(d_src, d_a, d_b, NA, NB);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_a_gpu.data(), d_a, NA*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_b_gpu.data(), d_b, NB*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b));

    bool pass = true;
    for (int i = 0; i < NA; i++) { if (std::abs(h_a_cpu[i]-h_a_gpu[i])>1e-6f) { pass=false; break; } }
    if (pass) for (int i = 0; i < NB; i++) { if (std::abs(h_b_cpu[i]-h_b_gpu[i])>1e-6f) { pass=false; break; } }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
