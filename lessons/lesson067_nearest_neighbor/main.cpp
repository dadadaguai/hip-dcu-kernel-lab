#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        printf("HIP Error at %s:%d - %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void nearest_neighbor_gpu(const float* d_points, int* d_indices, int N);
void nearest_neighbor_cpu(const float* points, int* indices, int N);

int main() {
    const int N = 1000;

    std::vector<float> h_points(N * 3);
    std::vector<int> h_idx_gpu(N, -1), h_idx_cpu(N, -1);

    srand(42);
    for (int i = 0; i < N * 3; i++)
        h_points[i] = ((float)rand() / RAND_MAX - 0.5f) * 2000.0f;

    nearest_neighbor_cpu(h_points.data(), h_idx_cpu.data(), N);

    float *d_points;
    int *d_indices;
    HIP_CHECK(hipMalloc(&d_points, N * 3 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_indices, N * sizeof(int)));

    HIP_CHECK(hipMemcpy(d_points, h_points.data(), N * 3 * sizeof(float), hipMemcpyHostToDevice));

    nearest_neighbor_gpu(d_points, d_indices, N);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_idx_gpu.data(), d_indices, N * sizeof(int), hipMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N; i++) {
        if (h_idx_gpu[i] != h_idx_cpu[i]) {
            errors++;
            if (errors <= 5)
                printf("Mismatch at %d: GPU=%d, CPU=%d\n", i, h_idx_gpu[i], h_idx_cpu[i]);
        }
    }

    printf("Errors: %d / %d\n", errors, N);
    printf(errors == 0 ? "PASS\n" : "FAIL\n");

    HIP_CHECK(hipFree(d_points));
    HIP_CHECK(hipFree(d_indices));
    return 0;
}
