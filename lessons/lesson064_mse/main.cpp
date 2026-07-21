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

void mse_gpu(const float* d_predictions, const float* d_targets, float* d_mse, int N);
float mse_cpu(const float* predictions, const float* targets, int N);

int main() {
    const int N = 1000000;

    std::vector<float> h_pred(N), h_target(N);

    srand(42);
    for (int i = 0; i < N; i++) {
        h_pred[i] = ((float)rand() / RAND_MAX - 0.5f) * 100.0f;
        h_target[i] = ((float)rand() / RAND_MAX - 0.5f) * 100.0f;
    }

    float mse_cpu_val = mse_cpu(h_pred.data(), h_target.data(), N);

    float *d_pred, *d_target, *d_mse;
    HIP_CHECK(hipMalloc(&d_pred, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_target, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_mse, sizeof(float)));

    HIP_CHECK(hipMemcpy(d_pred, h_pred.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_target, h_target.data(), N * sizeof(float), hipMemcpyHostToDevice));

    mse_gpu(d_pred, d_target, d_mse, N);
    HIP_CHECK(hipDeviceSynchronize());

    float mse_gpu_val;
    HIP_CHECK(hipMemcpy(&mse_gpu_val, d_mse, sizeof(float), hipMemcpyDeviceToHost));

    float rel_err = fabsf(mse_gpu_val - mse_cpu_val) / (fabsf(mse_cpu_val) + 1e-8f);
    printf("CPU MSE: %f\n", mse_cpu_val);
    printf("GPU MSE: %f\n", mse_gpu_val);
    printf("Relative error: %e\n", rel_err);
    printf(rel_err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_pred));
    HIP_CHECK(hipFree(d_target));
    HIP_CHECK(hipFree(d_mse));
    return 0;
}
