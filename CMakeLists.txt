cmake_minimum_required(VERSION 3.24)
project(alchemist_3d VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

find_package(Vulkan REQUIRED COMPONENTS glslc)

# ----------------------------------------------------------------------------
# Engine Core Library (rhi, card, levels, sim, fem_3d, audio, anvil_acoustics, surface_nets, mixed_mpm, physical_bridge)
# ----------------------------------------------------------------------------
set(ENGINE_CORE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/rhi.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/card.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/levels.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/sim.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/fem_3d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/audio.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/anvil_acoustics.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/surface_nets.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/mixed_mpm.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/physical_bridge.cpp")

add_library(engine_core STATIC ${ENGINE_CORE_SOURCES})
target_include_directories(engine_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
target_link_libraries(engine_core PUBLIC Vulkan::Vulkan)
if(WIN32)
    target_link_libraries(engine_core PUBLIC winmm)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/levels.cpp")
    target_compile_definitions(engine_core PUBLIC ENGINE_HAS_LEVELS=1)
endif()

if(MSVC)
    target_compile_options(engine_core PUBLIC /W4 /utf-8 /EHsc)
    target_compile_definitions(engine_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(engine_core PUBLIC -Wall -Wextra -Wpedantic)
endif()

# ----------------------------------------------------------------------------
# Dynamic Vulkan 1.3 Shader Compilation (only when engine/shaders/* exist)
# ----------------------------------------------------------------------------
set(ENGINE_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders")
set(ENGINE_SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/shaders")

file(GLOB ENGINE_SHADER_FILES CONFIGURE_DEPENDS
    "${ENGINE_SHADER_SRC}/*.comp"
    "${ENGINE_SHADER_SRC}/*.vert"
    "${ENGINE_SHADER_SRC}/*.frag")
file(GLOB ENGINE_SHADER_INCLUDES CONFIGURE_DEPENDS
    "${ENGINE_SHADER_SRC}/*.glsl")

if(ENGINE_SHADER_FILES)
    set(ENGINE_SPIRV_OUTPUTS "")
    foreach(shader_path IN LISTS ENGINE_SHADER_FILES)
        get_filename_component(shader_name "${shader_path}" NAME)
        set(spv_out "${ENGINE_SHADER_OUT}/${shader_name}.spv")
        add_custom_command(
            OUTPUT "${spv_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${ENGINE_SHADER_OUT}"
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -I "${ENGINE_SHADER_SRC}" "${shader_path}" -o "${spv_out}"
            DEPENDS "${shader_path}" ${ENGINE_SHADER_INCLUDES}
            COMMENT "Compiling Vulkan 1.3 shader ${shader_name}"
            VERBATIM)
        list(APPEND ENGINE_SPIRV_OUTPUTS "${spv_out}")
    endforeach()
    add_custom_target(engine_shaders ALL DEPENDS ${ENGINE_SPIRV_OUTPUTS})
endif()

# ----------------------------------------------------------------------------
# Headless CLI Verifier (no Win32 / swapchain / VSync; runtime-relative assets)
# ----------------------------------------------------------------------------
add_executable(verify
    "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify/main.cpp")
target_link_libraries(verify PRIVATE engine_core)

if(TARGET engine_shaders)
    add_dependencies(verify engine_shaders)
    add_custom_command(TARGET verify POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:verify>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ENGINE_SHADER_OUT}" "$<TARGET_FILE_DIR:verify>/shaders"
        COMMENT "Staging compiled shaders next to verify executable")
endif()

# ----------------------------------------------------------------------------
# Headless 3D Modal & Quasistatic FEM Verifier (QM6/EAS-9 + FP64 Sparse LDLT)
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_fem/main.cpp")
    add_executable(verify_fem
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_fem/main.cpp")
    target_link_libraries(verify_fem PRIVATE engine_core)
endif()

# ----------------------------------------------------------------------------
# Headless 3D Lock-Free Modal Audio Verifier
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_audio/main.cpp")
    add_executable(verify_audio
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_audio/main.cpp")
    target_link_libraries(verify_audio PRIVATE engine_core)
endif()

# ----------------------------------------------------------------------------
# Headless 3D GPU Surface Nets Mesher Verifier
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_mesh/main.cpp")
    add_executable(verify_mesh
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_mesh/main.cpp")
    target_link_libraries(verify_mesh PRIVATE engine_core)
    if(TARGET engine_shaders)
        add_dependencies(verify_mesh engine_shaders)
    endif()
endif()

# ----------------------------------------------------------------------------
# Headless 3D GPU Ablation & Mode A vs Mode B Pareto Verifier
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_pareto/main.cpp")
    add_executable(verify_pareto
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_pareto/main.cpp")
    target_link_libraries(verify_pareto PRIVATE engine_core)
    if(TARGET engine_shaders)
        add_dependencies(verify_pareto engine_shaders)
    endif()
endif()

# ----------------------------------------------------------------------------
# Headless 3D GPU Mach-Adaptive Projection & Mixed Stiff Elastoplasticity Verifier
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_mixed/main.cpp")
    add_executable(verify_mixed
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_mixed/main.cpp")
    target_link_libraries(verify_mixed PRIVATE engine_core)
    if(TARGET engine_shaders)
        add_dependencies(verify_mixed engine_shaders)
    endif()
endif()

# ----------------------------------------------------------------------------
# Headless Sim-to-Physical Fabrication & Acoustic Matcher Verifier
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_physical/main.cpp")
    add_executable(verify_physical
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/verify_physical/main.cpp")
    target_link_libraries(verify_physical PRIVATE engine_core)
    if(TARGET engine_shaders)
        add_dependencies(verify_physical engine_shaders)
    endif()
endif()

# ----------------------------------------------------------------------------
# Real-World Physical Object Lab (3D QM6 FEM vs. Live Mic / WAV)
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/real_object_lab/main.cpp")
    add_executable(real_lab
        "${CMAKE_CURRENT_SOURCE_DIR}/apps/real_object_lab/main.cpp")
    target_link_libraries(real_lab PRIVATE engine_core)
    if(WIN32)
        target_link_libraries(real_lab PRIVATE winmm)
    endif()
endif()

# ----------------------------------------------------------------------------
# Interactive Triple-Bench 3D Workshop ("The Living Blade" + 3D Bell Pit + Live 3D Crucible)
# ----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/bench/CMakeLists.txt")
    add_subdirectory(apps/bench)
endif()

# ----------------------------------------------------------------------------
# CTest Suite (runs from repo root so relative paths like cards/ resolve cleanly)
# ----------------------------------------------------------------------------
add_test(
    NAME verify_self_test
    COMMAND $<TARGET_FILE:verify> --self-test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_self_test_validate
    COMMAND $<TARGET_FILE:verify> --self-test --validate
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

if(TARGET verify_fem)
    add_test(
        NAME verify_fem
        COMMAND $<TARGET_FILE:verify_fem>
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET verify_audio)
    add_test(
        NAME verify_audio
        COMMAND $<TARGET_FILE:verify_audio>
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET verify_mesh)
    add_test(
        NAME verify_mesh
        COMMAND $<TARGET_FILE:verify_mesh> --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET verify_pareto)
    add_test(
        NAME verify_pareto
        COMMAND $<TARGET_FILE:verify_pareto> --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET verify_mixed)
    add_test(
        NAME verify_mixed
        COMMAND $<TARGET_FILE:verify_mixed> --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET verify_physical)
    add_test(
        NAME verify_physical
        COMMAND $<TARGET_FILE:verify_physical> --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET real_lab)
    add_test(
        NAME verify_real_lab
        COMMAND $<TARGET_FILE:real_lab> --self-test
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(TARGET living_blade)
    add_test(
        NAME living_blade_autoplay_validate
        COMMAND $<TARGET_FILE:living_blade> "--autoplay-shot=${CMAKE_CURRENT_BINARY_DIR}/living_blade_ci.bmp" --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(
        NAME living_blade_bell_autoplay_validate
        COMMAND $<TARGET_FILE:living_blade> "--autoplay-bell-shot=${CMAKE_CURRENT_BINARY_DIR}/bell_pit_ci.bmp" --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(
        NAME living_blade_crucible_autoplay_validate
        COMMAND $<TARGET_FILE:living_blade> "--autoplay-crucible-shot=${CMAKE_CURRENT_BINARY_DIR}/crucible_ci.bmp" --validate
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/baker/test_card_pack.py")
    add_test(
        NAME baker_python_tests
        COMMAND Python3::Interpreter -B -m unittest baker/test_card_pack.py
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/paper/reproduce_all.py")
    add_test(
        NAME paper_repro_self_check
        COMMAND Python3::Interpreter -B paper/reproduce_all.py --self-check
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# Auto-discover any Material Card v1 directories present under cards/*/card.json
file(GLOB DISCOVERED_CARDS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cards/*/card.json")
foreach(card_json IN LISTS DISCOVERED_CARDS)
    get_filename_component(card_dir "${card_json}" DIRECTORY)
    get_filename_component(card_name "${card_dir}" NAME)
    add_test(
        NAME "verify_card_${card_name}"
        COMMAND $<TARGET_FILE:verify> --card "cards/${card_name}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach()

# Headless 3D GPU Physics CI Gates
add_test(
    NAME verify_wave
    COMMAND $<TARGET_FILE:verify> --test=wave
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_wave_validate
    COMMAND $<TARGET_FILE:verify> --test=wave --slab2d --validate
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_plate
    COMMAND $<TARGET_FILE:verify> --test=plate
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_plate_al
    COMMAND $<TARGET_FILE:verify> --test=plate-al
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_jet
    COMMAND $<TARGET_FILE:verify> --test=jet
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_taylor
    COMMAND $<TARGET_FILE:verify> --test=taylor
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_stefan
    COMMAND $<TARGET_FILE:verify> --test=stefan
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_jominy
    COMMAND $<TARGET_FILE:verify> --test=jominy
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_test(
    NAME verify_mlp
    COMMAND $<TARGET_FILE:verify> --test=mlp
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
