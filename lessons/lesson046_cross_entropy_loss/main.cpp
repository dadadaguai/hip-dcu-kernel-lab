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

void cross_entropy_gpu(const float* d_logits, const int* d_labels, float* d_loss, int N, int C);
float cross_entropy_cpu(const float* logits, const int* true_labels, int N, int C);

int main() {
    const int N = 64, C = 10;

    std::vector<float> h_logits(N * C);
    std::vector<int> h_labels(N);

    srand(42);
    for (auto& v : h_logits) v = ((float)rand() / RAND_MAX - 0.5f) * 10.0f;
    for (auto& v : h_labels) v = rand() % C;

    float cpu_loss = cross_entropy_cpu(h_logits.data(), h_labels.data(), N, C);

    float *d_logits, *d_loss;
    int *d_labels;
    HIP_CHECK(hipMalloc(&d_logits, N * C * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_labels, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_loss, sizeof(float)));

    HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), N * C * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_labels, h_labels.data(), N * sizeof(int), hipMemcpyHostToDevice));

    cross_entropy_gpu(d_logits, d_labels, d_loss, N, C);
    HIP_CHECK(hipDeviceSynchronize());

    float gpu_loss;
    HIP_CHECK(hipMemcpy(&gpu_loss, d_loss, sizeof(float), hipMemcpyDeviceToHost));

    float err = fabsf(gpu_loss - cpu_loss);
    printf("CPU loss: %f\n", cpu_loss);
    printf("GPU loss: %f\n", gpu_loss);
    printf("Error: %e\n", err);
    printf(err < 1e-4f ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_logits));
    HIP_CHECK(hipFree(d_labels));
    HIP_CHECK(hipFree(d_loss));
    return 0;
}
