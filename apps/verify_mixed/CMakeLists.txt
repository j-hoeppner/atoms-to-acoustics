cmake_minimum_required(VERSION 3.24)
project(verify_mixed_standalone VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED COMPONENTS glslc)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# ----------------------------------------------------------------------------
# Engine Subset Library (rhi, card, sim, mixed_mpm)
# ----------------------------------------------------------------------------
add_library(engine_mixed_core STATIC
    "${REPO_ROOT}/engine/src/rhi.cpp"
    "${REPO_ROOT}/engine/src/card.cpp"
    "${REPO_ROOT}/engine/src/sim.cpp"
    "${REPO_ROOT}/engine/src/mixed_mpm.cpp")

target_include_directories(engine_mixed_core PUBLIC
    "${REPO_ROOT}/engine/include")

target_link_libraries(engine_mixed_core PUBLIC Vulkan::Vulkan)
if(WIN32)
    target_link_libraries(engine_mixed_core PUBLIC winmm)
endif()

if(MSVC)
    target_compile_options(engine_mixed_core PUBLIC /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
    target_compile_definitions(engine_mixed_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(engine_mixed_core PUBLIC -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O2>)
endif()

# ----------------------------------------------------------------------------
# Vulkan 1.3 Compute Shaders (SimEngine + project_3d.comp, -O -Werror)
# ----------------------------------------------------------------------------
set(SHADER_SRC "${REPO_ROOT}/engine/shaders")
set(SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders")

set(REQUIRED_SHADERS
    brick_alloc.comp
    sort_keys.comp
    radix_sort.comp
    g2p2g.comp
    grid.comp
    stats.comp
    project_3d.comp)

file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS "${SHADER_SRC}/*.glsl")

set(SPIRV_OUTPUTS "")
foreach(shader_name IN LISTS REQUIRED_SHADERS)
    set(shader_path "${SHADER_SRC}/${shader_name}")
    set(spv_out "${SHADER_OUT}/${shader_name}.spv")
    add_custom_command(
        OUTPUT "${spv_out}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_OUT}"
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -Werror -I "${SHADER_SRC}" "${shader_path}" -o "${spv_out}"
        DEPENDS "${shader_path}" ${SHADER_INCLUDES}
        COMMENT "Compiling Vulkan 1.3 shader ${shader_name}"
        VERBATIM)
    list(APPEND SPIRV_OUTPUTS "${spv_out}")
endforeach()

add_custom_target(mixed_shaders ALL DEPENDS ${SPIRV_OUTPUTS})

# ----------------------------------------------------------------------------
# Headless Wave 4 Mixed & Mach-Adaptive Solver Verifier
# ----------------------------------------------------------------------------
add_executable(verify_mixed "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(verify_mixed PRIVATE engine_mixed_core)
add_dependencies(verify_mixed mixed_shaders)

add_custom_command(TARGET verify_mixed POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify_mixed>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT}" "$<TARGET_FILE_DIR:verify_mixed>/shaders"
    COMMENT "Staging compiled SPIR-V shaders next to verify_mixed")
