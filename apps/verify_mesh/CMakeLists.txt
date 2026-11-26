cmake_minimum_required(VERSION 3.24)
project(verify_mesh_suite VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED COMPONENTS glslc)
find_program(SPIRV_VAL_EXECUTABLE NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/Bin")

get_filename_component(ALCHEMIST_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# ----------------------------------------------------------------------------
# Engine Core Library (rhi, card, sim, levels, fem_3d, audio, surface_nets)
# ----------------------------------------------------------------------------
set(MESH_ENGINE_SOURCES
    "${ALCHEMIST_REPO_ROOT}/engine/src/rhi.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/card.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/sim.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/levels.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/fem_3d.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/audio.cpp"
    "${ALCHEMIST_REPO_ROOT}/engine/src/surface_nets.cpp"
)

add_library(mesh_engine_core STATIC ${MESH_ENGINE_SOURCES})
target_include_directories(mesh_engine_core PUBLIC
    "${ALCHEMIST_REPO_ROOT}/engine/include")
target_link_libraries(mesh_engine_core PUBLIC Vulkan::Vulkan)
if(WIN32)
    target_link_libraries(mesh_engine_core PUBLIC winmm)
endif()
target_compile_definitions(mesh_engine_core PUBLIC ENGINE_HAS_LEVELS=1)

if(MSVC)
    target_compile_options(mesh_engine_core PUBLIC /W4 /utf-8 /EHsc)
    target_compile_definitions(mesh_engine_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(mesh_engine_core PUBLIC -Wall -Wextra -Wpedantic)
endif()

# ----------------------------------------------------------------------------
# Compile Engine Compute Shaders (Vulkan 1.3, glslc -O -Werror + spirv-val)
# ----------------------------------------------------------------------------
set(ENGINE_SHADER_SRC "${ALCHEMIST_REPO_ROOT}/engine/shaders")
set(ENGINE_SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders")

file(GLOB ENGINE_COMP_FILES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.comp")
file(GLOB ENGINE_GLSL_INCLUDES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.glsl")

set(ENGINE_SPIRV_OUTPUTS "")
foreach(shader_path IN LISTS ENGINE_COMP_FILES)
    get_filename_component(shader_name "${shader_path}" NAME)
    set(spv_out "${ENGINE_SHADER_OUT}/${shader_name}.spv")
    if(SPIRV_VAL_EXECUTABLE)
        add_custom_command(
            OUTPUT "${spv_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ENGINE_SHADER_OUT}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -Werror -I "${ENGINE_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
            COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${spv_out}"
            DEPENDS "${shader_path}" ${ENGINE_GLSL_INCLUDES}
            COMMENT "Compiling and validating Vulkan 1.3 shader ${shader_name}"
            VERBATIM)
    else()
        add_custom_command(
            OUTPUT "${spv_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ENGINE_SHADER_OUT}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -Werror -I "${ENGINE_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
            DEPENDS "${shader_path}" ${ENGINE_GLSL_INCLUDES}
            COMMENT "Compiling Vulkan 1.3 shader ${shader_name}"
            VERBATIM)
    endif()
    list(APPEND ENGINE_SPIRV_OUTPUTS "${spv_out}")
endforeach()
add_custom_target(verify_mesh_shaders ALL DEPENDS ${ENGINE_SPIRV_OUTPUTS})

# ----------------------------------------------------------------------------
# Headless GPU Surface Nets Verification Executable
# ----------------------------------------------------------------------------
add_executable(verify_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(verify_mesh PRIVATE mesh_engine_core)
add_dependencies(verify_mesh verify_mesh_shaders)

if(MSVC)
    target_compile_options(verify_mesh PRIVATE /W4 /utf-8 /EHsc)
endif()

add_custom_command(TARGET verify_mesh POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify_mesh>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:verify_mesh>/shaders"
    COMMENT "Staging compiled shaders next to verify_mesh executable")
