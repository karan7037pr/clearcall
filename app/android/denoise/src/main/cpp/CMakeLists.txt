cmake_minimum_required(VERSION 3.22.1)
project(clearcall_denoise CXX)
add_library(clearcall_denoise SHARED denoise.cpp)
target_link_libraries(clearcall_denoise dl log)
