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

void rainbow_table_cpu(unsigned int* hash, int n, int rounds);
void rainbow_table_gpu(unsigned int* d_hash, int n, int rounds);

int main() {
    std::cout << "==============================" << std::endl;
    std::cout << "Lesson 007 : Rainbow Table" << std::endl;
    std::cout << "==============================" << std::endl;

    const int N = 1024, ROUNDS = 10;
    std::vector<unsigned int> h_orig(N), h_cpu(N), h_gpu(N);

    for (int i = 0; i < N; i++) h_orig[i] = rand() % 1000000;
    h_cpu = h_orig;
    h_gpu = h_orig;

    rainbow_table_cpu(h_cpu.data(), N, ROUNDS);

    unsigned int* d_hash;
    HIP_CHECK(hipMalloc(&d_hash, N * sizeof(unsigned int)));
    HIP_CHECK(hipMemcpy(d_hash, h_gpu.data(), N * sizeof(unsigned int), hipMemcpyHostToDevice));

    rainbow_table_gpu(d_hash, N, ROUNDS);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_hash, N * sizeof(unsigned int), hipMemcpyDeviceToHost));

    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (h_cpu[i] != h_gpu[i]) {
            std::cout << "Mismatch at index " << i << std::endl;
            pass = false;
            break;
        }
    }

    std::cout << (pass ? "\nPASS!" : "\nFAIL!") << std::endl;
    HIP_CHECK(hipFree(d_hash));
    return pass ? 0 : 1;
}
