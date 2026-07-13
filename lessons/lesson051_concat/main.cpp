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


void concat_cpu(const float* a, const float* b, float* c, int na, int nb);
void concat_gpu(const float* d_a, const float* d_b, float* d_c, int na, int nb);

int main() {
    std::cout << "=== Lesson 051: Concat ===\n\n";
    const int NA = 500000, NB = 500000, N = NA + NB;
    std::vector<float> h_a(NA), h_b(NB), h_c_cpu(N), h_c_gpu(N);
    for (int i = 0; i < NA; i++) h_a[i] = (float)(rand()%1000)/100.0f;
    for (int i = 0; i < NB; i++) h_b[i] = (float)(rand()%1000)/100.0f;

    concat_cpu(h_a.data(), h_b.data(), h_c_cpu.data(), NA, NB);

    float *d_a, *d_b, *d_c;
    HIP_CHECK(hipMalloc(&d_a, NA*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b, NB*sizeof(float)));
    HIP_CHECK(hipMalloc(&d_c, N*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), NA*sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), NB*sizeof(float), hipMemcpyHostToDevice));
    concat_gpu(d_a, d_b, d_c, NA, NB);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_c_gpu.data(), d_c, N*sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_c));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_c_cpu[i] - h_c_gpu[i]) > 1e-6f) { pass = false; break; }
    }
    std::cout << "\n=== " << (pass ? "PASS" : "FAIL") << " ===" << std::endl;
    return pass ? 0 : 1;
}
