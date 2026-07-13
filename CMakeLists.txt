cmake_minimum_required(VERSION 3.21)
project(hip-dcu-kernel-lab LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Shared include directory for all lessons
set(PROJECT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include")

# Add each lesson as a subdirectory
add_subdirectory(lessons/lesson001_hello_hip)
add_subdirectory(lessons/lesson002_device_info)
add_subdirectory(lessons/lesson003_vector_copy)
