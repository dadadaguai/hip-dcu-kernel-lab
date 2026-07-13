#include <iostream>
#include <hip/hip_runtime.h>

int main()
{
    int count = 0;

    hipError_t err = hipGetDeviceCount(&count);

    std::cout 
        << "hipGetDeviceCount error: "
        << hipGetErrorString(err)
        << std::endl;


    std::cout 
        << "device count = "
        << count
        << std::endl;


    for(int i = 0; i < count; i++)
    {
        hipDeviceProp_t prop;

        hipGetDeviceProperties(&prop, i);

        std::cout
            << "Device "
            << i
            << ": "
            << prop.name
            << std::endl;
    }

    return 0;
}

