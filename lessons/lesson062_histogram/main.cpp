#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void histogram_gpu(const int* d_input, int* d_histogram, int N, int num_bins);
void histogram_cpu(const int* input, int* histogram, int N, int num_bins);

int main() {
    const int N = 100000, num_bins = 64;

    std::vector<int> h_input(N);
    std::vector<int> h_hist_gpu(num_bins, 0), h_hist_cpu(num_bins, 0);

    srand(42);
    for (int i = 0; i < N; i++)
        h_input[i] = rand() % num_bins;

    histogram_cpu(h_input.data(), h_hist_cpu.data(), N, num_bins);

    int *d_input, *d_histogram;
    HIP_CHECK(hipMalloc(&d_input, N * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_histogram, num_bins * sizeof(int)));

    HIP_CHECK(hipMemcpy(d_input, h_input.data(), N * sizeof(int), hipMemcpyHostToDevice));

    histogram_gpu(d_input, d_histogram, N, num_bins);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_hist_gpu.data(), d_histogram, num_bins * sizeof(int), hipMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < num_bins; i++) {
        if (h_hist_gpu[i] != h_hist_cpu[i]) {
            errors++;
            if (errors <= 5)
                printf("Mismatch at bin %d: GPU=%d, CPU=%d\n", i, h_hist_gpu[i], h_hist_cpu[i]);
        }
    }

    printf("Errors: %d / %d bins\n", errors, num_bins);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_histogram));
    return 0;
}
