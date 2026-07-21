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

void seg_prefix_sum_cpu(const float* values, const int* flags, float* output, int n);
void seg_prefix_sum_gpu(const float* d_values, const int* d_flags, float* d_output, int n);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 036 : Segmented Prefix Sum" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 256;
    std::vector<float> h_values(N), h_cpu(N), h_gpu(N);
    std::vector<int> h_flags(N);

    h_flags[0] = 1;
    for (int i = 1; i < N; i++) h_flags[i] = (rand() % 5 == 0) ? 1 : 0;
    for (int i = 0; i < N; i++) h_values[i] = (float)(rand() % 20 - 10);

    seg_prefix_sum_cpu(h_values.data(), h_flags.data(), h_cpu.data(), N);

    float *d_values, *d_output;
    int *d_flags;
    HIP_CHECK(hipMalloc(&d_values, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_flags, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_values, h_values.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_flags, h_flags.data(), N * sizeof(int), hipMemcpyHostToDevice));

    seg_prefix_sum_gpu(d_values, d_flags, d_output, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_output, N * sizeof(float), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_cpu[i] - h_gpu[i]) > 1e-4f) {
            std::cout << "Mismatch at index " << i << ": cpu=" << h_cpu[i] << " gpu=" << h_gpu[i] << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_values));
    HIP_CHECK(hipFree(d_flags));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
