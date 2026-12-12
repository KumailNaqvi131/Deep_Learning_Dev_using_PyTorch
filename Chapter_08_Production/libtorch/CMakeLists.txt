cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(catfish-cpp)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(catfish-cpp main.cpp)
target_link_libraries(catfish-cpp "${TORCH_LIBRARIES}")
set_property(TARGET catfish-cpp PROPERTY CXX_STANDARD 17)
