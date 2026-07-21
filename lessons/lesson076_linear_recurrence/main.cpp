#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void linear_recurrence_gpu(const float* d_a, const float* d_x, float* d_h, int B, int L);
void linear_recurrence_cpu(const float* a, const float* x, float* h, int B, int L);

int main() {
    const int B = 32, L = 1024;
    const int total = B * L;

    std::vector<float> h_a(total), h_x(total);
    std::vector<float> h_h_gpu(total, 0.0f), h_h_cpu(total, 0.0f);

    srand(42);
    for (auto& v : h_a) v = 0.5f + (float)rand() / RAND_MAX * 0.5f;  // a in [0.5, 1.0]
    for (auto& v : h_x) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    linear_recurrence_cpu(h_a.data(), h_x.data(), h_h_cpu.data(), B, L);

    float *d_a, *d_x, *d_h;
    HIP_CHECK(hipMalloc(&d_a, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h, total * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_a, h_a.data(), total * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), total * sizeof(float), hipMemcpyHostToDevice));

    linear_recurrence_gpu(d_a, d_x, d_h, B, L);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_h_gpu.data(), d_h, total * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total; i++)
        max_err = fmaxf(max_err, fabsf(h_h_gpu[i] - h_h_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-3f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_h));
    return 0;
}
