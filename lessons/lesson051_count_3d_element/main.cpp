#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void count_3d_gpu(const int* d_input, int* d_count, int N, int M, int K, int p);
int count_3d_cpu(const int* input, int N, int M, int K, int p);

int main() {
    const int N = 10, M = 10, K = 10, p = 5;
    int total = N * M * K;

    std::vector<int> h_input(total);
    srand(42);
    for (auto& v : h_input) v = rand() % 10 + 1;

    int cpu_count = count_3d_cpu(h_input.data(), N, M, K, p);

    int *d_input, *d_count;
    HIP_CHECK(hipMalloc(&d_input, total * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_count, sizeof(int)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), total * sizeof(int), hipMemcpyHostToDevice));

    count_3d_gpu(d_input, d_count, N, M, K, p);
    HIP_CHECK(hipDeviceSynchronize());

    int gpu_count;
    HIP_CHECK(hipMemcpy(&gpu_count, d_count, sizeof(int), hipMemcpyDeviceToHost));

    printf("Target value: %d\n", p);
    printf("CPU count: %d\n", cpu_count);
    printf("GPU count: %d\n", gpu_count);
    printf(cpu_count == gpu_count ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_count));
    return 0;
}
