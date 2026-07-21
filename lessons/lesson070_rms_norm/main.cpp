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

void rms_norm_gpu(const float* d_input, float* d_output, float gamma, float beta,
                  int N, float eps);
void rms_norm_cpu(const float* input, float* output, float gamma, float beta,
                  int N, float eps);

int main() {
    const int N = 10000;
    const float gamma = 1.5f, beta = 0.5f, eps = 1e-5f;

    std::vector<float> h_input(N);
    std::vector<float> h_out_gpu(N, 0.0f), h_out_cpu(N, 0.0f);

    srand(42);
    for (auto& v : h_input) v = ((float)rand() / RAND_MAX - 0.5f) * 100.0f;

    rms_norm_cpu(h_input.data(), h_out_cpu.data(), gamma, beta, N, eps);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(float), hipMemcpyHostToDevice));

    rms_norm_gpu(d_input, d_output, gamma, beta, N, eps);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < N; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
