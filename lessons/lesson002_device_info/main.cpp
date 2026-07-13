#include <hip/hip_runtime.h>
#include <iostream>
#include <iomanip>

void print_device_properties() {
    int device_count = 0;
    hipGetDeviceCount(&device_count);

    if (device_count == 0) {
        std::cerr << "Error: No HIP-capable device found.\n";
        exit(1);
    }

    std::cout << "Found " << device_count << " HIP device(s).\n\n";

    for (int i = 0; i < device_count; ++i) {
        hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, i);

        std::cout << "=== Device " << i << ": " << prop.name << " ===\n";

        std::cout << std::left;
        auto row = [](const char* label, auto val) {
            std::cout << "  " << std::setw(40) << label << val << "\n";
        };

        row("Compute Capability:",       prop.major << "." << prop.minor);
        row("Multiprocessors (CU):",     prop.multiProcessorCount);
        row("Max Threads per Block:",    prop.maxThreadsPerBlock);
        row("Max Block Dim X:",          prop.maxThreadsDim[0]);
        row("Max Block Dim Y:",          prop.maxThreadsDim[1]);
        row("Max Block Dim Z:",          prop.maxThreadsDim[2]);
        row("Max Grid Dim X:",           prop.maxGridSize[0]);
        row("Max Grid Dim Y:",           prop.maxGridSize[1]);
        row("Max Grid Dim Z:",           prop.maxGridSize[2]);
        row("Warp Size:",                prop.warpSize);
        row("Clock Rate (MHz):",         prop.clockRate / 1000);
        row("Total Global Mem (GB):",    prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        row("Shared Mem per Block (KB):",prop.sharedMemPerBlock / 1024.0);
        row("Registers per Block:",      prop.regsPerBlock);
        row("Max Threads per CU:",       prop.maxThreadsPerMultiProcessor);
        row("L2 Cache Size (MB):",       prop.l2CacheSize / (1024.0 * 1024.0));
        row("Const Mem (KB):",           prop.totalConstMem / 1024.0);
        row("Memory Bus Width (bits):",  prop.memoryBusWidth);
        row("Memory Clock Rate (MHz):",  prop.memoryClockRate / 1000);
        row("Peak Memory BW (GB/s):",
            2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
        row("Unified Addressing:",       prop.unifiedAddressing ? "Yes" : "No");
        row("Concurrent Kernels:",       prop.concurrentKernels ? "Yes" : "No");
        row("Cooperative Launch:",       prop.cooperativeLaunch ? "Yes" : "No");

        std::cout << "\n";
    }
}

int main() {
    std::cout << "=== Lesson 002: Device Info ===\n\n";
    print_device_properties();
    std::cout << "=== Done ===" << std::endl;
    return 0;
}
