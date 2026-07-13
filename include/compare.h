#pragma once

#include <cmath>
#include <iostream>
#include <string>

template <typename T>
bool compare(const T* cpu, const T* gpu, size_t n,
             double rtol = 1e-5, double atol = 1e-8) {
    for (size_t i = 0; i < n; ++i) {
        double diff = std::abs(static_cast<double>(cpu[i]) - static_cast<double>(gpu[i]));
        double ref  = std::abs(static_cast<double>(cpu[i]));
        if (diff > atol + rtol * ref) {
            std::cerr << "Mismatch at index " << i
                      << ": CPU=" << std::scientific << cpu[i]
                      << " GPU=" << gpu[i]
                      << " diff=" << diff << "\n";
            return false;
        }
    }
    return true;
}

template <typename T>
bool compare_and_report(const T* cpu, const T* gpu, size_t n,
                        const std::string& name = "",
                        double rtol = 1e-5, double atol = 1e-8) {
    bool ok = compare(cpu, gpu, n, rtol, atol);
    if (ok) {
        std::cout << "[" << name << "] PASS\n";
    } else {
        std::cout << "[" << name << "] FAIL\n";
    }
    return ok;
}
