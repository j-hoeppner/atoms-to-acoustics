cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(alchemist_verify_pareto VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    set(PARETO_STANDALONE TRUE)
    get_filename_component(ALCHEMIST_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
else()
    set(PARETO_STANDALONE FALSE)
    set(ALCHEMIST_REPO_ROOT "${CMAKE_SOURCE_DIR}")
endif()

# ----------------------------------------------------------------------------
# Standalone engine_core (rhi, card, sim, fem_3d) + Vulkan 1.3 compute shaders
# Built cleanly via:
#   cmake -S apps/verify_pareto -B build_pareto
#   cmake --build build_pareto --config Release
# ----------------------------------------------------------------------------
if(PARETO_STANDALONE)
    set(PARETO_ENGINE_SOURCES
        "${ALCHEMIST_REPO_ROOT}/engine/src/rhi.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/card.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/sim.cpp"
        "${ALCHEMIST_REPO_ROOT}/engine/src/fem_3d.cpp"
    )
    add_library(pareto_engine_core STATIC ${PARETO_ENGINE_SOURCES})
    target_include_directories(pareto_engine_core PUBLIC
        "${ALCHEMIST_REPO_ROOT}/engine/include")
    target_link_libraries(pareto_engine_core PUBLIC Vulkan::Vulkan)
    if(WIN32)
        target_link_libraries(pareto_engine_core PUBLIC winmm)
    endif()

    if(MSVC)
        target_compile_options(pareto_engine_core PUBLIC /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
        target_compile_definitions(pareto_engine_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
    else()
        target_compile_options(pareto_engine_core PUBLIC -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
    endif()

    set(PARETO_ENGINE_LIB pareto_engine_core)

    # Compile Vulkan 1.3 engine compute shaders (-O -Werror)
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
    add_custom_target(pareto_engine_shaders ALL DEPENDS ${ENGINE_SPIRV_OUTPUTS})
else()
    set(PARETO_ENGINE_LIB engine_core)
endif()

# ----------------------------------------------------------------------------
# Executable: verify_pareto
# ----------------------------------------------------------------------------
add_executable(verify_pareto
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

target_link_libraries(verify_pareto PRIVATE ${PARETO_ENGINE_LIB})

if(MSVC)
    target_compile_options(verify_pareto PRIVATE /W4 /utf-8 /EHsc $<$<CONFIG:Release>:/O2>)
    target_compile_definitions(verify_pareto PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(verify_pareto PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
endif()

if(PARETO_STANDALONE)
    add_dependencies(verify_pareto pareto_engine_shaders)
    add_custom_command(TARGET verify_pareto POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify_pareto>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:verify_pareto>/shaders"
        COMMENT "Staging compiled Vulkan 1.3 SPIR-V shaders next to verify_pareto")
elseif(TARGET engine_shaders)
    add_dependencies(verify_pareto engine_shaders)
    add_custom_command(TARGET verify_pareto POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify_pareto>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:verify_pareto>/shaders"
        COMMENT "Staging compiled Vulkan 1.3 SPIR-V shaders next to verify_pareto")
endif()
