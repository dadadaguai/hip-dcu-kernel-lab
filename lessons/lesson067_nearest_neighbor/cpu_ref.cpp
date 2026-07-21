#include <cfloat>

// CPU参考实现: 最近邻搜索
void nearest_neighbor_cpu(const float* points, int* indices, int N) {
    for (int i = 0; i < N; i++) {
        float xi = points[i * 3 + 0];
        float yi = points[i * 3 + 1];
        float zi = points[i * 3 + 2];

        float min_dist = FLT_MAX;
        int min_idx = -1;

        for (int j = 0; j < N; j++) {
            if (j == i) continue;
            float dx = points[j * 3 + 0] - xi;
            float dy = points[j * 3 + 1] - yi;
            float dz = points[j * 3 + 2] - zi;
            float dist = dx * dx + dy * dy + dz * dz;
            if (dist < min_dist) {
                min_dist = dist;
                min_idx = j;
            }
        }
        indices[i] = min_idx;
    }
}
