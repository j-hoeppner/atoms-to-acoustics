cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(living_blade_bench VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    set(BENCH_STANDALONE TRUE)
    get_filename_component(ALCHEMIST_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
else()
    set(BENCH_STANDALONE FALSE)
    set(ALCHEMIST_REPO_ROOT "${CMAKE_SOURCE_DIR}")
endif()

# ----------------------------------------------------------------------------
# Standalone engine_core + engine compute shaders when built via
#   cmake -S apps/bench -B build_bench
# ----------------------------------------------------------------------------
if(BENCH_STANDALONE)
    set(BENCH_ENGINE_SOURCES
        "${ALCHEMIST_REPO_ROOT}/engine/src/rhi.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/card.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/sim.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/fem_3d.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/audio.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/levels.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/surface_nets.cpp"
    )
    add_library(bench_engine_core STATIC ${BENCH_ENGINE_SOURCES})
    target_include_directories(bench_engine_core PUBLIC
        "${ALCHEMIST_REPO_ROOT}/engine/include")
    target_link_libraries(bench_engine_core PUBLIC Vulkan::Vulkan)
    if(WIN32)
        target_link_libraries(bench_engine_core PUBLIC winmm)
    endif()
    target_compile_definitions(bench_engine_core PUBLIC ENGINE_HAS_LEVELS=1)

    if(MSVC)
        target_compile_options(bench_engine_core PUBLIC /W4 /utf-8 /EHsc)
        target_compile_definitions(bench_engine_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
    else()
        target_compile_options(bench_engine_core PUBLIC -Wall -Wextra -Wpedantic)
    endif()

    set(BENCH_ENGINE_LIB bench_engine_core)

    # Compile engine compute shaders for SimEngine
    set(ENGINE_SHADER_SRC "${ALCHEMIST_REPO_ROOT}/engine/shaders")
    set(ENGINE_SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/engine_shaders")
    file(GLOB ENGINE_COMP_FILES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.comp")
    file(GLOB ENGINE_GLSL_INCLUDES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.glsl")
    set(ENGINE_SPIRV_OUTPUTS "")
    foreach(shader_path IN LISTS ENGINE_COMP_FILES)
        get_filename_component(shader_name "${shader_path}" NAME)
        set(spv_out "${ENGINE_SHADER_OUT}/${shader_name}.spv")
        add_custom_command(
            OUTPUT "${spv_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ENGINE_SHADER_OUT}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -Werror -I "${ENGINE_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
            DEPENDS "${shader_path}" ${ENGINE_GLSL_INCLUDES}
            COMMENT "Compiling engine compute shader ${shader_name}"
            VERBATIM)
        list(APPEND ENGINE_SPIRV_OUTPUTS "${spv_out}")
    endforeach()
    add_custom_target(bench_engine_shaders ALL DEPENDS ${ENGINE_SPIRV_OUTPUTS})
else()
    set(BENCH_ENGINE_LIB engine_core)
endif()

# ----------------------------------------------------------------------------
# Living Blade 3D Graphics Shaders (Vulkan 1.3, -O -Werror)
# ----------------------------------------------------------------------------
set(BENCH_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(BENCH_SHADER_OUT "${CMAKE_BINARY_DIR}/bench_shaders")

file(GLOB BENCH_SHADER_FILES CONFIGURE_DEPENDS
    "${BENCH_SHADER_SRC}/*.vert"
    "${BENCH_SHADER_SRC}/*.frag"
    "${BENCH_SHADER_SRC}/*.comp")
file(GLOB BENCH_SHADER_INCLUDES CONFIGURE_DEPENDS
    "${BENCH_SHADER_SRC}/*.glsl")

set(BENCH_SPIRV_OUTPUTS "")
foreach(shader_path IN LISTS BENCH_SHADER_FILES)
    get_filename_component(shader_name "${shader_path}" NAME)
    set(spv_out "${BENCH_SHADER_OUT}/${shader_name}.spv")
    add_custom_command(
        OUTPUT "${spv_out}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${BENCH_SHADER_OUT}"
        COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -Werror -I "${BENCH_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
        DEPENDS "${shader_path}" ${BENCH_SHADER_INCLUDES}
        COMMENT "Compiling Living Blade shader ${shader_name}"
        VERBATIM)
    list(APPEND BENCH_SPIRV_OUTPUTS "${spv_out}")
endforeach()
add_custom_target(living_blade_shaders ALL DEPENDS ${BENCH_SPIRV_OUTPUTS})

# ----------------------------------------------------------------------------
# Executable: living_blade
# ----------------------------------------------------------------------------
add_executable(living_blade
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

target_link_libraries(living_blade PRIVATE ${BENCH_ENGINE_LIB} Vulkan::Vulkan)
if(WIN32)
    target_link_libraries(living_blade PRIVATE gdi32 user32 winmm)
    target_compile_definitions(living_blade PRIVATE VK_USE_PLATFORM_WIN32_KHR WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

if(MSVC)
    target_compile_options(living_blade PRIVATE /W4 /utf-8 /EHsc)
    target_compile_definitions(living_blade PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

add_dependencies(living_blade living_blade_shaders)
if(BENCH_STANDALONE)
    add_dependencies(living_blade bench_engine_shaders)
    add_custom_command(TARGET living_blade POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:living_blade>/shaders"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:living_blade>/bench_shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:living_blade>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${BENCH_SHADER_OUT}" "$<TARGET_FILE_DIR:living_blade>/bench_shaders"
        COMMENT "Staging engine + Living Blade SPIR-V shaders")
else()
    set_target_properties(living_blade PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    if(TARGET engine_shaders)
        add_dependencies(living_blade engine_shaders)
    endif()
    add_custom_command(TARGET living_blade POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:living_blade>/bench_shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${BENCH_SHADER_OUT}" "$<TARGET_FILE_DIR:living_blade>/bench_shaders"
        COMMENT "Staging Living Blade SPIR-V shaders")
endif()
