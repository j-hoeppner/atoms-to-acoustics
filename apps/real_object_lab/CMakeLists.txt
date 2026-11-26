cmake_minimum_required(VERSION 3.24)
project(real_object_lab VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_executable(real_lab
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
    "${REPO_ROOT}/engine/src/fem_3d.cpp"
    "${REPO_ROOT}/engine/src/audio.cpp"
    "${REPO_ROOT}/engine/src/anvil_acoustics.cpp"
    "${REPO_ROOT}/engine/src/physical_bridge.cpp")

target_include_directories(real_lab PRIVATE
    "${REPO_ROOT}/engine/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/vk_stub")

target_compile_definitions(real_lab PRIVATE
    REAL_LAB_STANDALONE_NO_VULKAN=1)

if(WIN32)
    target_link_libraries(real_lab PRIVATE winmm)
endif()

if(MSVC)
    target_compile_options(real_lab PRIVATE /W4 /utf-8 /EHsc)
    target_compile_definitions(real_lab PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(real_lab PRIVATE -Wall -Wextra -Wpedantic)
endif()
