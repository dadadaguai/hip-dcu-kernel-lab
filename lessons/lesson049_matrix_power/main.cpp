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

void matrix_power_gpu(const float* d_input, float* d_output, int N, int P);
void matrix_power_cpu(const float* input, float* output, int N, int P);

int main() {
    const int N = 16, P = 3;

    std::vector<float> h_input(N * N);
    std::vector<float> h_out_gpu(N * N, 0.0f), h_out_cpu(N * N, 0.0f);

    srand(42);
    for (auto& v : h_input) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    matrix_power_cpu(h_input.data(), h_out_cpu.data(), N, P);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * N * sizeof(float), hipMemcpyHostToDevice));

    matrix_power_gpu(d_input, d_output, N, P);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, N * N * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < N * N; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-2f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
