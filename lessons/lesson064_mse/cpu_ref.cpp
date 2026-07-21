// CPU参考实现: 均方误差 (MSE)
float mse_cpu(const float* predictions, const float* targets, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        float diff = predictions[i] - targets[i];
        sum += diff * diff;
    }
    return sum / N;
}
