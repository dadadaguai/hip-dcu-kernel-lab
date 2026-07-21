#include <hip/hip_runtime.h>
#include <cfloat>

// TODO: 实现最近邻搜索
// 对每个点i，找到距离最近的点j≠i
__global__ void nearest_neighbor_kernel(const float* points, int* indices, int N) {
    // int i = blockIdx.x * blockDim.x + threadIdx.x;
    // if (i >= N) return;
    //
    // float xi = points[i * 3 + 0];
    // float yi = points[i * 3 + 1];
    // float zi = points[i * 3 + 2];
    //
    // float min_dist = FLT_MAX;
    // int min_idx = -1;
    //
    // for (int j = 0; j < N; j++) {
    //     if (j == i) continue;
    //     float dx = points[j * 3 + 0] - xi;
    //     float dy = points[j * 3 + 1] - yi;
    //     float dz = points[j * 3 + 2] - zi;
    //     float dist = dx * dx + dy * dy + dz * dz;
    //     if (dist < min_dist) {
    //         min_dist = dist;
    //         min_idx = j;
    //     }
    // }
    // indices[i] = min_idx;
}

void nearest_neighbor_gpu(const float* d_points, int* d_indices, int N) {
    // int block_size = 256;
    // int grid_size = (N + block_size - 1) / block_size;
    // nearest_neighbor_kernel<<<grid_size, block_size>>>(d_points, d_indices, N);
}
