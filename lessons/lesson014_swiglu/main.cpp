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

void swiglu_cpu(const float* x, const float* gate, float* output, int n);
void swiglu_gpu(const float* d_x, const float* d_gate, float* d_output, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 014 : SwiGLU" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024;
    std::vector<float> h_x(N), h_gate(N), h_cpu(N), h_gpu(N);

    for (int i = 0; i < N; i++) {
        h_x[i] = (rand() % 2000 - 1000) / 100.0f;
        h_gate[i] = (rand() % 2000 - 1000) / 100.0f;
    }

    swiglu_cpu(h_x.data(), h_gate.data(), h_cpu.data(), N);

    float *d_x, *d_gate, *d_output;
    HIP_CHECK(hipMalloc(&d_x, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), N * sizeof(float), hipMemcpyHostToDevice));

    swiglu_gpu(d_x, d_gate, d_output, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-5f) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_gate));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
