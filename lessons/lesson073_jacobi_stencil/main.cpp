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

void jacobi_gpu(const float* d_input, float* d_output, int rows, int cols);
void jacobi_cpu(const float* input, float* output, int rows, int cols);

int main() {
    const int rows = 256, cols = 256;
    const int total = rows * cols;

    std::vector<float> h_input(total);
    std::vector<float> h_out_gpu(total, 0.0f), h_out_cpu(total, 0.0f);

    srand(42);
    for (auto& v : h_input) v = ((float)rand() / RAND_MAX - 0.5f) * 200.0f;

    jacobi_cpu(h_input.data(), h_out_cpu.data(), rows, cols);

    float *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, total * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, total * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), total * sizeof(float), hipMemcpyHostToDevice));

    jacobi_gpu(d_input, d_output, rows, cols);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_out_gpu.data(), d_output, total * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < total; i++)
        max_err = fmaxf(max_err, fabsf(h_out_gpu[i] - h_out_cpu[i]));

    printf("Max error: %e\n", max_err);
    printf(max_err < 1e-5f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
