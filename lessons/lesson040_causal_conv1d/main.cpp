#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call) \
do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(err) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

void causal_conv1d_cpu(const float* x, const float* weight, const float* bias,
                       float* output, int B, int L, int D, int K);
void causal_conv1d_gpu(const float* d_x, const float* d_weight, const float* d_bias,
                       float* d_output, int B, int L, int D, int K);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 040 : Causal Depthwise Conv1D" << std::endl;
    std::cout << "==============================" << std::endl;

    const int B = 2, L = 16, D = 8, K = 3;
    int x_size = B * L * D;
    std::vector<float> h_x(x_size), h_weight(D * K), h_bias(D);
    std::vector<float> h_cpu(x_size), h_gpu(x_size);

    for (int i = 0; i < x_size; i++) h_x[i] = (rand() % 200 - 100) / 100.0f;
    for (int i = 0; i < D * K; i++) h_weight[i] = (rand() % 200 - 100) / 100.0f;
    for (int i = 0; i < D; i++) h_bias[i] = 0.0f;

    causal_conv1d_cpu(h_x.data(), h_weight.data(), h_bias.data(), h_cpu.data(), B, L, D, K);

    float *d_x, *d_weight, *d_bias, *d_output;
    HIP_CHECK(hipMalloc(&d_x, x_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_weight, D * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bias, D * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, x_size * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), x_size * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_weight, h_weight.data(), D * K * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), D * sizeof(float), hipMemcpyHostToDevice));

    causal_conv1d_gpu(d_x, d_weight, d_bias, d_output, B, L, D, K);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, x_size * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < x_size; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-4f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_weight));
    HIP_CHECK(hipFree(d_bias)); HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
