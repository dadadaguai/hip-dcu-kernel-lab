#pragma once

#include <hip/hip_runtime.h>
#include <chrono>
#include <iostream>
#include <string>

class CpuTimer {
public:
    void start() { t0_ = std::chrono::high_resolution_clock::now(); }
    void stop()  { t1_ = std::chrono::high_resolution_clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(t1_ - t0_).count();
    }
    void print(const std::string& label = "CPU") const {
        std::cout << "[" << label << "] " << elapsed_ms() << " ms\n";
    }

private:
    std::chrono::high_resolution_clock::time_point t0_, t1_;
};

class GpuTimer {
public:
    GpuTimer()  { hipEventCreate(&start_); hipEventCreate(&stop_); }
    ~GpuTimer() { hipEventDestroy(start_); hipEventDestroy(stop_); }
    void start() { hipEventRecord(start_, 0); }
    void stop()  { hipEventRecord(stop_, 0); hipEventSynchronize(stop_); }
    float elapsed_ms() const {
        float ms = 0.f;
        hipEventElapsedTime(&ms, start_, stop_);
        return ms;
    }
    void print(const std::string& label = "GPU") const {
        std::cout << "[" << label << "] " << elapsed_ms() << " ms\n";
    }

private:
    hipEvent_t start_, stop_;
};
