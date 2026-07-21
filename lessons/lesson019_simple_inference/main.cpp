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

void simple_inference_cpu(const float* input, const float* W1, const float* b1,
                          const float* W2, const float* b2,
                          float* output, int batch, int hidden, int out_dim);
void simple_inference_gpu(const float* d_input, const float* d_W1, const float* d_b1,
                          const float* d_W2, const float* d_b2,
                          float* d_output, int batch, int hidden, int out_dim);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 019 : Simple Inference" << std::endl;
    std::cout << "==============================" << std::endl;

    const int BATCH = 32, HIDDEN = 64, OUT = 10;
    std::vector<float> h_input(BATCH*HIDDEN), h_W1(HIDDEN*HIDDEN), h_b1(HIDDEN);
    std::vector<float> h_W2(HIDDEN*OUT), h_b2(OUT);
    std::vector<float> h_cpu(BATCH*OUT), h_gpu(BATCH*OUT);

    for (auto& v : h_input) v = (rand() % 200 - 100) / 100.0f;
    for (auto& v : h_W1) v = (rand() % 200 - 100) / 100.0f;
    for (auto& v : h_b1) v = (rand() % 200 - 100) / 100.0f;
    for (auto& v : h_W2) v = (rand() % 200 - 100) / 100.0f;
    for (auto& v : h_b2) v = (rand() % 200 - 100) / 100.0f;

    simple_inference_cpu(h_input.data(), h_W1.data(), h_b1.data(),
                         h_W2.data(), h_b2.data(), h_cpu.data(), BATCH, HIDDEN, OUT);

    float *d_input, *d_W1, *d_b1, *d_W2, *d_b2, *d_output;
    HIP_CHECK(hipMalloc(&d_input, BATCH*HIDDEN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_W1, HIDDEN*HIDDEN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b1, HIDDEN * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_W2, HIDDEN*OUT * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_b2, OUT * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, BATCH*OUT * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), BATCH*HIDDEN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_W1, h_W1.data(), HIDDEN*HIDDEN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b1, h_b1.data(), HIDDEN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_W2, h_W2.data(), HIDDEN*OUT * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b2, h_b2.data(), OUT * sizeof(float), hipMemcpyHostToDevice));

    simple_inference_gpu(d_input, d_W1, d_b1, d_W2, d_b2, d_output, BATCH, HIDDEN, OUT);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, BATCH*OUT * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < BATCH*OUT; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-3f) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_W1));
    HIP_CHECK(hipFree(d_b1));
    HIP_CHECK(hipFree(d_W2));
    HIP_CHECK(hipFree(d_b2));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
