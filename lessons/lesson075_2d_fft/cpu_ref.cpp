#include <cmath>

// CPU参考实现: 2D DFT (行-列分解)
void fft2d_cpu(const float* signal, float* spectrum, int M, int N) {
    // 临时缓冲区用于行变换结果
    float* temp = new float[M * N * 2];

    // 步骤1: 对每行做1D DFT
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < N; k++) {
            float sum_re = 0.0f, sum_im = 0.0f;
            for (int n = 0; n < N; n++) {
                float angle = -2.0f * (float)M_PI * k * n / N;
                float cos_val = cosf(angle);
                float sin_val = sinf(angle);
                int idx = m * N + n;
                float re = signal[idx * 2];
                float im = signal[idx * 2 + 1];
                sum_re += re * cos_val - im * sin_val;
                sum_im += re * sin_val + im * cos_val;
            }
            int out_idx = m * N + k;
            temp[out_idx * 2] = sum_re;
            temp[out_idx * 2 + 1] = sum_im;
        }
    }

    // 步骤2: 对每列做1D DFT
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < M; k++) {
            float sum_re = 0.0f, sum_im = 0.0f;
            for (int m = 0; m < M; m++) {
                float angle = -2.0f * (float)M_PI * k * m / M;
                float cos_val = cosf(angle);
                float sin_val = sinf(angle);
                int idx = m * N + n;
                float re = temp[idx * 2];
                float im = temp[idx * 2 + 1];
                sum_re += re * cos_val - im * sin_val;
                sum_im += re * sin_val + im * cos_val;
            }
            int out_idx = k * N + n;
            spectrum[out_idx * 2] = sum_re;
            spectrum[out_idx * 2 + 1] = sum_im;
        }
    }

    delete[] temp;
}
