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

void subarray_sum_3d_gpu(const int* d_input, long long* d_result, int N, int M, int K,
                         int S_DEP, int E_DEP, int S_ROW, int E_ROW, int S_COL, int E_COL);
long long subarray_sum_3d_cpu(const int* input, int N, int M, int K,
                              int S_DEP, int E_DEP, int S_ROW, int E_ROW, int S_COL, int E_COL);

int main() {
    const int N = 10, M = 10, K = 10;
    const int S_DEP = 2, E_DEP = 7, S_ROW = 1, E_ROW = 5, S_COL = 3, E_COL = 8;
    int total = N * M * K;

    std::vector<int> h_input(total);
    srand(42);
    for (auto& v : h_input) v = rand() % 10 + 1;

    long long cpu_sum = subarray_sum_3d_cpu(h_input.data(), N, M, K,
                                            S_DEP, E_DEP, S_ROW, E_ROW, S_COL, E_COL);

    int *d_input;
    long long *d_result;
    HIP_CHECK(hipMalloc(&d_input, total * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_result, sizeof(long long)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), total * sizeof(int), hipMemcpyHostToDevice));

    subarray_sum_3d_gpu(d_input, d_result, N, M, K, S_DEP, E_DEP, S_ROW, E_ROW, S_COL, E_COL);
    HIP_CHECK(hipDeviceSynchronize());

    long long gpu_sum;
    HIP_CHECK(hipMemcpy(&gpu_sum, d_result, sizeof(long long), hipMemcpyDeviceToHost));

    printf("CPU sum: %lld\n", cpu_sum);
    printf("GPU sum: %lld\n", gpu_sum);
    printf(cpu_sum == gpu_sum ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_result));
    return 0;
}
