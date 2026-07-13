cmake_minimum_required(VERSION 3.21)
project(lesson003_vector_copy LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_SOURCE_DIR}/../../include)

add_executable(lesson003_vector_copy main.cpp kernel.hip cpu_ref.cpp)
