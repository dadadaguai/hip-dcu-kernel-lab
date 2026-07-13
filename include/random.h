#pragma once

#include <random>
#include <vector>

inline std::vector<float> random_float(size_t n, float lo = -1.f, float hi = 1.f) {
    std::vector<float> v(n);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < n; ++i) v[i] = dist(gen);
    return v;
}

inline std::vector<int> random_int(size_t n, int lo = -100, int hi = 100) {
    std::vector<int> v(n);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(lo, hi);
    for (size_t i = 0; i < n; ++i) v[i] = dist(gen);
    return v;
}
