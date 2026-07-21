#include <iostream>
#include <vector>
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

int max_subarray_cpu(const int* input, int n, int window_size);
void max_subarray_gpu(const int* d_input, int* d_output, int n, int window_size);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 033 : Max Subarray Sum" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024, W = 16;
    std::vector<int> h_input(N);
    for (int i = 0; i < N; i++) h_input[i] = rand() % 21 - 10;

    int cpu_max = max_subarray_cpu(h_input.data(), N, W);

    int *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(int), hipMemcpyHostToDevice));

    max_subarray_gpu(d_input, d_output, N, W);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_max;
    HIP_CHECK(hipMemcpy(&gpu_max, d_output, sizeof(int), hipMemcpyDeviceToHost));

    bool pass = (cpu_max == gpu_max);
    std::cout << "CPU max: " << cpu_max << std::endl;
    std::cout << "GPU max: " << gpu_max << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
