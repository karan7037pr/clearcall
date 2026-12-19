cmake_minimum_required(VERSION 3.22.1)
project(clearcall_yuv CXX)
add_library(clearcall_yuv SHARED yuvconv.cpp)
target_compile_options(clearcall_yuv PRIVATE -O3 -Wall -Wextra)
