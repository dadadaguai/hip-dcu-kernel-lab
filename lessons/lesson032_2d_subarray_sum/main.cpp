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

int subarray_sum_2d_cpu(const int* input, int M, int s_row, int e_row, int s_col, int e_col);
void subarray_sum_2d_gpu(const int* d_input, int* d_output, int M, int s_row, int e_row, int s_col, int e_col);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 032 : 2D Subarray Sum" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 64, M = 64;
    const int S_ROW = 10, E_ROW = 50, S_COL = 5, E_COL = 40;
    std::vector<int> h_input(N * M);

    for (int i = 0; i < N * M; i++) h_input[i] = rand() % 10 + 1;

    int cpu_sum = subarray_sum_2d_cpu(h_input.data(), M, S_ROW, E_ROW, S_COL, E_COL);

    int *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * M * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * M * sizeof(int), hipMemcpyHostToDevice));

    subarray_sum_2d_gpu(d_input, d_output, M, S_ROW, E_ROW, S_COL, E_COL);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_sum;
    HIP_CHECK(hipMemcpy(&gpu_sum, d_output, sizeof(int), hipMemcpyDeviceToHost));

    bool pass = (cpu_sum == gpu_sum);
    std::cout << "CPU sum: " << cpu_sum << std::endl;
    std::cout << "GPU sum: " << gpu_sum << std::endl;
    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return pass ? 0 : 1;
}
