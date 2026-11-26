cmake_minimum_required(VERSION 3.24)
project(verify_audio VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(engine_audio3d STATIC
    "${REPO_ROOT}/engine/src/fem_3d.cpp"
    "${REPO_ROOT}/engine/src/audio.cpp"
    "${REPO_ROOT}/engine/src/anvil_acoustics.cpp"
)
target_include_directories(engine_audio3d PUBLIC
    "${REPO_ROOT}/engine/include"
)

if(WIN32)
    target_link_libraries(engine_audio3d PUBLIC winmm)
endif()

add_executable(verify_audio
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
)
target_link_libraries(verify_audio PRIVATE engine_audio3d)

if(MSVC)
    target_compile_options(engine_audio3d PUBLIC /W4 /utf-8 /EHsc)
    target_compile_options(engine_audio3d PRIVATE $<$<CONFIG:Release>:/O2>)
    target_compile_definitions(engine_audio3d PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_compile_options(verify_audio PRIVATE /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(engine_audio3d PUBLIC -Wall -Wextra -Wpedantic)
    target_compile_options(engine_audio3d PRIVATE $<$<CONFIG:Release>:-O3>)
    target_compile_options(verify_audio PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
endif()
