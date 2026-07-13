#include <vector>
void histogram_cpu(const float* x, int* hist, int n, int num_bins, float lo, float hi) {
    for (int i = 0; i < num_bins; i++) hist[i] = 0;
    float bin_width = (hi - lo) / num_bins;
    for (int i = 0; i < n; i++) {
        int bin = (int)((x[i] - lo) / bin_width);
        if (bin >= 0 && bin < num_bins) hist[bin]++;
    }
}
