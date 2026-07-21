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

void conv3d_gpu(const float* d_input, const float* d_kernel, float* d_output,
                int in_d, int in_r, int in_c, int k_d, int k_r, int k_c);
void conv3d_cpu(const float* input, const float* kernel, float* output,
                int in_d, int in_r, int in_c, int k_d, int k_r, int k_c);

int main() {
    const int in_d = 8, in_r = 16, in_c = 16;
    const int k_d = 3, k_r = 3, k_c = 3;
    const int out_d = in_d - k_d + 1, out_r = in_r - k_r + 1, out_c = in_c - k_c + 1;

    int in_size = in_d * in_r * in_c;
    int k_size = k_d * k_r * k_c;
    int out_size = out_d * out_r * out_c;

    std::vector<float> h_input(in_size), h_kernel(k_size);
    std::vector<float> h_out_gpu(out_size, 0.0f), h_out_cpu(out_size, 0.0f);

    srand(42);
    for (auto& v : h_input) v = (float)rand() / RAND_MAX;
    for (auto& v : h_kernel) v = (float)rand() / RAND_MAX;

    conv3d_cpu(h_input.data(), h_kernel.data(), h_out_cpu.data(), in_d, in_r, in_c, k_d, k_r, k_c);

    float *d_input, *d_kernel, *d_output;
    HIP_CHECK(hipMalloc(&d_input, in_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kernel, k_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, out_size * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), in_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kernel, h_kernel.data(), k_size * sizeof(float), hipMemcpyHostToDevice));

    conv3d_gpu(d_input, d_kernel, d_output, in_d, in_r, in_c, k_d, k_r, k_c);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, out_size * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < out_size; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_kernel));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
