cmake_minimum_required(VERSION 3.21)
project(lesson001_hello_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_SOURCE_DIR}/../../include)

add_executable(lesson001_hello_hip main.cpp kernel.hip cpu_ref.cpp)
