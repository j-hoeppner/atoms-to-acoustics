cmake_minimum_required(VERSION 3.24)
project(verify_fem VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(engine_fem3d STATIC
    "${REPO_ROOT}/engine/src/fem_3d.cpp"
)
target_include_directories(engine_fem3d PUBLIC
    "${REPO_ROOT}/engine/include"
)

add_executable(verify_fem
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
)
target_link_libraries(verify_fem PRIVATE engine_fem3d)

if(MSVC)
    target_compile_options(engine_fem3d PUBLIC /W4 /utf-8 /EHsc)
    target_compile_options(engine_fem3d PRIVATE $<$<CONFIG:Release>:/O2>)
    target_compile_definitions(engine_fem3d PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_compile_options(verify_fem PRIVATE /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(engine_fem3d PUBLIC -Wall -Wextra -Wpedantic)
    target_compile_options(engine_fem3d PRIVATE $<$<CONFIG:Release>:-O3>)
    target_compile_options(verify_fem PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
endif()
