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

void count_element_gpu(const int* d_input, int* d_output, int N, int k);
int count_element_cpu(const int* input, int N, int k);

int main() {
    const int N = 1000000, k = 42;

    std::vector<int> h_input(N);
    srand(42);
    for (int i = 0; i < N; i++)
        h_input[i] = rand() % 100;

    int count_cpu = count_element_cpu(h_input.data(), N, k);

    int *d_input, *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(int)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(int), hipMemcpyHostToDevice));

    count_element_gpu(d_input, d_output, N, k);
    HIP_CHECK(hipDeviceSynchronize());

    int count_gpu;
    HIP_CHECK(hipMemcpy(&count_gpu, d_output, sizeof(int), hipMemcpyDeviceToHost));

    printf("CPU count: %d\n", count_cpu);
    printf("GPU count: %d\n", count_gpu);
    printf(count_gpu == count_cpu ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
