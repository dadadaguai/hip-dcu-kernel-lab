#include <cstring>

// CPU参考实现: 流压缩
void stream_compaction_cpu(const float* A, float* out, int N) {
    memset(out, 0, N * sizeof(float));
    int write_idx = 0;
    for (int i = 0; i < N; i++) {
        if (A[i] > 0.0f) {
            out[write_idx++] = A[i];
        }
    }
}
