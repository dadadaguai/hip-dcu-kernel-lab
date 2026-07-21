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

void subarray_sum_gpu(const int* d_input, long long* d_output, int N, int S, int E);
long long subarray_sum_cpu(const int* input, int N, int S, int E);

int main() {
    const int N = 1000000, S = 100000, E = 900000;

    std::vector<int> h_input(N);
    srand(42);
    for (int i = 0; i < N; i++)
        h_input[i] = rand() % 10 + 1;

    long long sum_cpu = subarray_sum_cpu(h_input.data(), N, S, E);

    int *d_input;
    long long *d_output;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_output, sizeof(long long)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(int), hipMemcpyHostToDevice));

    subarray_sum_gpu(d_input, d_output, N, S, E);
    HIP_CHECK(hipDeviceSynchronize());

    long long sum_gpu;
    HIP_CHECK(hipMemcpy(&sum_gpu, d_output, sizeof(long long), hipMemcpyDeviceToHost));

    printf("CPU sum: %lld\n", sum_cpu);
    printf("GPU sum: %lld\n", sum_gpu);
    printf(sum_gpu == sum_cpu ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    return 0;
}
