cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(verify_physical VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    set(PHYS_STANDALONE TRUE)
    get_filename_component(ALCHEMIST_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
else()
    set(PHYS_STANDALONE FALSE)
    set(ALCHEMIST_REPO_ROOT "${CMAKE_SOURCE_DIR}")
endif()

# ----------------------------------------------------------------------------
# Standalone Engine Core + Wave 5 Physical Bridge + Vulkan 1.3 Compute Shaders
# ----------------------------------------------------------------------------
if(PHYS_STANDALONE)
    set(PHYS_ENGINE_SOURCES
        "${ALCHEMIST_REPO_ROOT}/engine/src/rhi.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/card.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/sim.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/levels.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/fem_3d.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/audio.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/surface_nets.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/mixed_mpm.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/physical_bridge.cpp"
    )

    add_library(physical_engine_core STATIC ${PHYS_ENGINE_SOURCES})
    target_include_directories(physical_engine_core PUBLIC
        "${ALCHEMIST_REPO_ROOT}/engine/include")
    target_link_libraries(physical_engine_core PUBLIC Vulkan::Vulkan)
    if(WIN32)
        target_link_libraries(physical_engine_core PUBLIC winmm)
    endif()
    target_compile_definitions(physical_engine_core PUBLIC ENGINE_HAS_LEVELS=1)

    if(MSVC)
        target_compile_options(physical_engine_core PUBLIC /W4 /utf-8 /EHsc)
        target_compile_definitions(physical_engine_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
    else()
        target_compile_options(physical_engine_core PUBLIC -Wall -Wextra -Wpedantic)
    endif()

    set(PHYS_ENGINE_LIB physical_engine_core)

    # Compile Vulkan 1.3 engine compute shaders (*.comp)
    set(ENGINE_SHADER_SRC "${ALCHEMIST_REPO_ROOT}/engine/shaders")
    set(ENGINE_SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders")

    file(GLOB ENGINE_COMP_FILES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.comp")
    file(GLOB ENGINE_GLSL_INCLUDES CONFIGURE_DEPENDS "${ENGINE_SHADER_SRC}/*.glsl")

    set(ENGINE_SPIRV_OUTPUTS "")
    foreach(shader_path IN LISTS ENGINE_COMP_FILES)
        get_filename_component(shader_name "${shader_path}" NAME)
        set(spv_out "${ENGINE_SHADER_OUT}/${shader_name}.spv")
        add_custom_command(
            OUTPUT "${spv_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ENGINE_SHADER_OUT}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -I "${ENGINE_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
            DEPENDS "${shader_path}" ${ENGINE_GLSL_INCLUDES}
            COMMENT "Compiling Vulkan 1.3 compute shader ${shader_name}"
            VERBATIM)
        list(APPEND ENGINE_SPIRV_OUTPUTS "${spv_out}")
    endforeach()
    add_custom_target(physical_engine_shaders ALL DEPENDS ${ENGINE_SPIRV_OUTPUTS})
else()
    set(PHYS_ENGINE_LIB engine_core)
endif()

# ----------------------------------------------------------------------------
# Headless Wave 5 Sim-to-Physical World Bridge Verifier
# ----------------------------------------------------------------------------
add_executable(verify_physical
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
)

if(NOT PHYS_STANDALONE)
    target_sources(verify_physical PRIVATE
        "${ALCHEMIST_REPO_ROOT}/engine/src/physical_bridge.cpp")
endif()

target_link_libraries(verify_physical PRIVATE ${PHYS_ENGINE_LIB} Vulkan::Vulkan)
if(WIN32)
    target_link_libraries(verify_physical PRIVATE winmm)
endif()

if(MSVC)
    target_compile_options(verify_physical PRIVATE /W4 /utf-8 /EHsc)
    target_compile_definitions(verify_physical PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(verify_physical PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(PHYS_STANDALONE)
    add_dependencies(verify_physical physical_engine_shaders)
    add_custom_command(TARGET verify_physical POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify_physical>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:verify_physical>/shaders"
        COMMENT "Staging compiled SPIR-V shaders next to verify_physical executable")
else()
    if(TARGET engine_shaders)
        add_dependencies(verify_physical engine_shaders)
    endif()
endif()
