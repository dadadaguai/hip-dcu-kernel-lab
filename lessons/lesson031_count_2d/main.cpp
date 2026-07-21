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

int count_2d_cpu(const int* input, int n, int k);
void count_2d_gpu(const int* d_input, int* d_output, int n, int k);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 031 : Count 2D Element" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 64, M = 64, K_VAL = 5;
    const int total = N * M;
    std::vector<int> h_input(total);

    for (int i = 0; i < total; i++) h_input[i] = rand() % 10 + 1;

    int cpu_count = count_2d_cpu(h_input.data(), total, K_VAL);

    int *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, total * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), total * sizeof(int), hipMemcpyHostToDevice));

    count_2d_gpu(d_input, d_output, total, K_VAL);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_count;
    HIP_CHECK(hipMemcpy(&gpu_count, d_output, sizeof(int), hipMemcpyDeviceToHost));

    bool pass = (cpu_count == gpu_count);
    std::cout << "CPU count: " << cpu_count << std::endl;
    std::cout << "GPU count: " << gpu_count << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
