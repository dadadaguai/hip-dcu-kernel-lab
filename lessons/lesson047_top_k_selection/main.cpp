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

void top_k_gpu(const float* d_input, float* d_output, int N, int k);
void top_k_cpu(const float* input, float* output, int N, int k);

int main() {
    const int N = 1000, k = 10;

    std::vector<float> h_input(N);
    std::vector<float> h_out_gpu(k, 0.0f), h_out_cpu(k, 0.0f);

    srand(42);
    for (auto& v : h_input) v = ((float)rand() / RAND_MAX - 0.5f) * 100.0f;

    top_k_cpu(h_input.data(), h_out_cpu.data(), N, k);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, k * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));

    top_k_gpu(d_input, d_output, N, k);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, k * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < k; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Top-%d results (CPU): ", k);
    for (int i = 0; i < k; i++) printf("%.2f ", h_out_cpu[i]);
    printf("\nMax error: %e\n", max_err);
    printf(max_err < 1e-5f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
