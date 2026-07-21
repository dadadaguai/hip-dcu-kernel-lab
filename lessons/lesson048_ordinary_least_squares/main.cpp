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

void ols_gpu(const float* d_X, const float* d_y, float* d_beta, int n_samples, int n_features);
void ols_cpu(const float* X, const float* y, float* beta, int n_samples, int n_features);

int main() {
    const int n_samples = 32, n_features = 4;

    std::vector<float> h_X(n_samples * n_features), h_y(n_samples);
    std::vector<float> h_beta_gpu(n_features, 0.0f), h_beta_cpu(n_features, 0.0f);

    srand(42);
    for (auto& v : h_X) v = ((float)rand() / RAND_MAX - 0.5f) * 10.0f;
    for (auto& v : h_y) v = ((float)rand() / RAND_MAX - 0.5f) * 100.0f;

    ols_cpu(h_X.data(), h_y.data(), h_beta_cpu.data(), n_samples, n_features);

    float *d_X, *d_y, *d_beta;
    HIP_CHECK(hipMalloc(&d_X, n_samples * n_features * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, n_samples * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta, n_features * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_X, h_X.data(), n_samples * n_features * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y, h_y.data(), n_samples * sizeof(float), hipMemcpyHostToDevice));

    ols_gpu(d_X, d_y, d_beta, n_samples, n_features);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_beta_gpu.data(), d_beta, n_features * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < n_features; i++)
        max_err = fmaxf(max_err, fabsf(h_beta_gpu[i] - h_beta_cpu[i]));

    printf("CPU beta: ");
    for (int i = 0; i < n_features; i++) printf("%.4f ", h_beta_cpu[i]);
    printf("\nGPU beta: ");
    for (int i = 0; i < n_features; i++) printf("%.4f ", h_beta_gpu[i]);
    printf("\nMax error: %e\n", max_err);
    printf(max_err < 1e-2f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_beta));
    return 0;
}
