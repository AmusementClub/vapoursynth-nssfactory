# SPDX-License-Identifier: GPL-2.0-only
# CUDA backend libnss_cuda (namespace nss_cuda). Plan: docs/cuda-plan.md,
# decisions D13 (architectures/toolkit) and D18 (flag classes) in docs/plan.md.

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR "NSS_ENABLE_CUDA=ON but no CUDA compiler was found; put nvcc on PATH or set CMAKE_CUDA_COMPILER")
endif()
enable_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  message(FATAL_ERROR "libnss_cuda is built with nvcc only (found ${CMAKE_CUDA_COMPILER_ID})")
endif()
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.4)
  message(FATAL_ERROR "libnss_cuda requires CUDA 12.4 or newer (found ${CMAKE_CUDA_COMPILER_VERSION})")
endif()
find_package(CUDAToolkit REQUIRED)
# <windows.h> (pulled in by the CUDA headers) must not define min/max macros
# over std::min/std::max.
if(WIN32)
  add_compile_definitions(NOMINMAX)
  # nvcc's host compiler here is cl.exe; CCCL (CUB) from CUDA 13 rejects its
  # traditional preprocessor. Host-side preprocessing only.
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# D13: native cubins for the four supported generations plus compute_75 PTX as
# an untested best-effort JIT fallback for every other sm_75+ device.
# "default" applies that policy; any other value is passed through unchanged
# (e.g. -DNSS_CUDA_ARCHITECTURES=120-real for a faster single-GPU dev build).
set(NSS_CUDA_ARCHITECTURES "default" CACHE STRING
    "CUDA architectures for libnss_cuda; 'default' = 75/86/89/120 cubins + compute_75 PTX")
if(NSS_CUDA_ARCHITECTURES STREQUAL "default")
  set(NSS_CUDA_ARCH_LIST 75-real 86-real 89-real)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    list(APPEND NSS_CUDA_ARCH_LIST 120-real)
  else()
    message(WARNING "CUDA ${CMAKE_CUDA_COMPILER_VERSION} cannot generate sm_120; RTX 50-series GPUs will run the compute_75 PTX through the driver JIT")
  endif()
  list(APPEND NSS_CUDA_ARCH_LIST 75-virtual)
else()
  set(NSS_CUDA_ARCH_LIST ${NSS_CUDA_ARCHITECTURES})
endif()
# nvcc compiles a source's architectures in parallel (--threads; 0 = one per
# CPU). With five targets a source is bound by the slowest, and the build by
# its largest sources (bm3d/kernels.cu: 384 s -> 121 s on four cores,
# 2026-10-27; SASS and PTX identical, about 0.8 GB of memory per target).
# No effect on a single-architecture build.
set(NSS_CUDA_NVCC_THREADS "0" CACHE STRING "nvcc --threads for libnss_cuda's sources (0 = one per CPU, 1 = serial)")
if(NOT NSS_CUDA_NVCC_THREADS MATCHES "^[0-9]+$")
  message(FATAL_ERROR "NSS_CUDA_NVCC_THREADS must be a non-negative integer, got '${NSS_CUDA_NVCC_THREADS}'")
endif()
set(NSS_CUDA_THREADS_OPTION "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--threads ${NSS_CUDA_NVCC_THREADS}>")
# Split into cubin and PTX sets for the runtime support classification.
set(NSS_CUDA_CUBIN_ARCHS "")
set(NSS_CUDA_PTX_ARCHS "")
foreach(arch IN LISTS NSS_CUDA_ARCH_LIST)
  if(NOT arch MATCHES "^([0-9]+)(-real|-virtual)?$")
    message(FATAL_ERROR "Unsupported entry in NSS_CUDA_ARCHITECTURES: ${arch}")
  endif()
  set(number "${CMAKE_MATCH_1}")
  if(NOT CMAKE_MATCH_2 STREQUAL "-virtual")
    list(APPEND NSS_CUDA_CUBIN_ARCHS ${number})
  endif()
  if(NOT CMAKE_MATCH_2 STREQUAL "-real")
    list(APPEND NSS_CUDA_PTX_ARCHS ${number})
  endif()
endforeach()
string(JOIN "," NSS_CUDA_CUBIN_ARCHS_CSV ${NSS_CUDA_CUBIN_ARCHS})
string(JOIN "," NSS_CUDA_PTX_ARCHS_CSV ${NSS_CUDA_PTX_ARCHS})
string(JOIN "," NSS_CUDA_ARCH_STRING ${NSS_CUDA_ARCH_LIST})
message(STATUS "NSSFactory CUDA ${CMAKE_CUDA_COMPILER_VERSION}: architectures ${NSS_CUDA_ARCH_STRING}")

# Isolation guard (D3/D4): the CUDA tree reaches only the backend-neutral
# frontend and params headers, never CPU kernels or CPU host code.
file(GLOB_RECURSE NSS_CUDA_GUARDED CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*")
nss_forbid_cpu_includes("CUDA backend" ${NSS_CUDA_GUARDED})

# D18 flag classes. Every .cu belongs to exactly one class; configure fails on
# an unassigned or doubly-assigned file. CUDA_IEEE keeps IEEE division/sqrt and
# denormals; approximations that mirror the CPU (FastExp) use explicit
# intrinsics in the source instead of --use_fast_math.
set(NSS_CUDA_IEEE_OPTIONS -O3 --fmad=true -prec-div=true -prec-sqrt=true -ftz=false)
set(NSS_CUDA_IEEE_SOURCES
  bm3d/kernels.cu
  common/aggregate.cu
  common/match.cu
  common/match_column.cu
  common/match_square.cu
  common/match_window.cu
  common/nonfinite.cu
  lssc/kernels.cu
  mcwnnm/kernels.cu
  ncsr/kernels.cu
  nlh/kernels.cu
  nlm/kernels.cu
  runtime/gpu_fill.cu
  runtime/pointer_table.cu
  runtime/probe.cu
  twsc/kernels.cu
  wnnm/kernels.cu
)
# Ports of a CPU model (DA3D, BM4D, PNLM): no contraction, so that every fused
# multiply-add is the explicit fmaf the CPU kernel also fuses. Their
# transforms keep the CPU's arithmetic; since 2026-10-22 their sums (DA3D) and
# matching (BM4D on sm_80+) do not, so the output is close to the CPU's, not
# the same bits (tests/cuda/test_cuda_{da3d,bm4d}_live.py); PNLM's are the
# same bits (tests/cuda/test_cuda_pnlm_live.py).
set(NSS_CUDA_EXACT_OPTIONS -O3 --fmad=false -prec-div=true -prec-sqrt=true -ftz=false)
set(NSS_CUDA_EXACT_SOURCES
  bm4d/kernels.cu
  da3d/kernels.cu
  pnlm/kernels.cu
  runtime/format16_kernel.cu
)
set(NSS_CUDA_CLASSIFIED ${NSS_CUDA_IEEE_SOURCES} ${NSS_CUDA_EXACT_SOURCES})
set(_nss_cuda_dedup ${NSS_CUDA_CLASSIFIED})
list(REMOVE_DUPLICATES _nss_cuda_dedup)
if(NOT NSS_CUDA_CLASSIFIED STREQUAL _nss_cuda_dedup)
  message(FATAL_ERROR "CUDA source listed in more than one flag class")
endif()
file(GLOB_RECURSE NSS_CUDA_ALL_CU CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")
set(_nss_cuda_unclassified ${NSS_CUDA_ALL_CU})
list(REMOVE_ITEM _nss_cuda_unclassified ${NSS_CUDA_CLASSIFIED})
if(_nss_cuda_unclassified)
  message(FATAL_ERROR "CUDA sources without a flag-class assignment: ${_nss_cuda_unclassified}")
endif()
set(_nss_cuda_stale ${NSS_CUDA_CLASSIFIED})
list(REMOVE_ITEM _nss_cuda_stale ${NSS_CUDA_ALL_CU})
if(_nss_cuda_stale)
  message(FATAL_ERROR "CUDA flag-class entries without a source file: ${_nss_cuda_stale}")
endif()
set_source_files_properties(${NSS_CUDA_IEEE_SOURCES} PROPERTIES
  COMPILE_OPTIONS "${NSS_CUDA_IEEE_OPTIONS}")
set_source_files_properties(${NSS_CUDA_EXACT_SOURCES} PROPERTIES
  COMPILE_OPTIONS "${NSS_CUDA_EXACT_OPTIONS}")

# Opt in by real code-generation target. An sm_NN cubin and a compute_NN
# fallback share the same __CUDA_ARCH__ pass, so tuning that pass would also
# change the JIT input for unrelated GPUs. Keep the release images untouched.
set(NSS_CUDA_BM3D_SPILL_ARCHS "" CACHE STRING "Experimental BM3D Wiener register tuning, native SM list")
set(NSS_CUDA_NLM_SPILL_ARCHS "" CACHE STRING "Experimental NLM tile register tuning, native SM list")
function(nss_cuda_spill_targets source setting)
  set(targets "")
  foreach(sm IN LISTS ${setting})
    if(NOT sm MATCHES "^(75|80|86|87|89|90)$" OR NOT sm IN_LIST NSS_CUDA_CUBIN_ARCHS)
      message(FATAL_ERROR "${setting}: '${sm}' must be a built native target from 75, 80, 86, 87, 89, 90")
    endif()
    if(sm IN_LIST NSS_CUDA_PTX_ARCHS)
      message(FATAL_ERROR "${setting}: sm_${sm} shares compute_${sm} PTX. Use ${sm}-real without ${sm}-virtual for this experiment.")
    endif()
    list(APPEND targets "__CUDA_ARCH__==${sm}0")
  endforeach()
  if(targets)
    list(REMOVE_DUPLICATES targets)
    list(JOIN targets "||" condition)
    set_property(SOURCE ${source} APPEND PROPERTY COMPILE_DEFINITIONS
      "NSS_CUDA_TUNE_SPILLS=(${condition})")
  endif()
endfunction()
nss_cuda_spill_targets(bm3d/kernels.cu NSS_CUDA_BM3D_SPILL_ARCHS)
nss_cuda_spill_targets(nlm/kernels.cu NSS_CUDA_NLM_SPILL_ARCHS)

# The warp Wiener's contraction sites are specific to the tested compiler,
# build type and native image. Keep the default compute_75 fallback. SM75
# scheduling uses separate entry points selected on the host, never a
# change to the launch bounds of an existing PTX kernel.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_EQUAL 13.3.73 AND
   CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  if("75" IN_LIST NSS_CUDA_CUBIN_ARCHS)
    set_property(SOURCE bm3d/kernels.cu APPEND PROPERTY COMPILE_DEFINITIONS
      "$<$<CONFIG:Release>:NSS_CUDA_BM3D_SM75_WIENER=1>")
  endif()
  if("120" IN_LIST NSS_CUDA_CUBIN_ARCHS AND NOT "120" IN_LIST NSS_CUDA_PTX_ARCHS)
    set_property(SOURCE bm3d/kernels.cu APPEND PROPERTY COMPILE_DEFINITIONS
      "$<$<CONFIG:Release>:NSS_CUDA_BM3D_SM120_WIENER=1>")
  endif()
endif()

# Host-side runtime (plain C++) shared by every filter.
set(NSS_CUDA_RUNTIME_SOURCES
  runtime/context.cpp
  runtime/device.cpp
  runtime/format16.cpp
  runtime/frame_io.cpp
  runtime/frame_memory.cpp
  runtime/gpu_frames.cpp
  runtime/memory.cpp
  runtime/vs_api43.cpp
)

# VapourSynth R81 GPU frames for all filters: built whenever the VapourSynth
# headers have VSVulkan4.h with getExportableFrameFilter (R81 and later; CI
# and the release packages pin R81). One binary for every core: the plugin
# declares API 4.0 and only runtime/vs_api43.cpp sees the 4.3 VSAPI members.
# Older headers build the plugin without GPU frames. (Trees configured before
# r4 cached the old NSS_CUDA_GPU_FRAMES option: dropped here.)
unset(NSS_CUDA_GPU_FRAMES CACHE)
set(NSS_CUDA_GPU_FRAMES OFF)
find_file(NSS_CUDA_VSVULKAN_HEADER VSVulkan4.h PATHS "${VapourSynth_INCLUDE_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(NSS_CUDA_VSVULKAN_HEADER)
  file(STRINGS "${NSS_CUDA_VSVULKAN_HEADER}" _nss_cuda_exportable_frame REGEX "getExportableFrameFilter")
  if(_nss_cuda_exportable_frame)
    set(NSS_CUDA_GPU_FRAMES ON)
  endif()
endif()
set(NSS_CUDA_GPU_FRAMES ${NSS_CUDA_GPU_FRAMES} PARENT_SCOPE)
if(NSS_CUDA_GPU_FRAMES)
  find_path(NSS_CUDA_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h
            HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
  if(NSS_CUDA_VULKAN_INCLUDE_DIR)
    set(_nss_cuda_vulkan_include "${NSS_CUDA_VULKAN_INCLUDE_DIR}")
  else()
    # None installed: the Vulkan backend's pinned Vulkan-Headers.
    set(NSS_VK_HEADERS_ONLY ON)
    include("${PROJECT_SOURCE_DIR}/cmake/Vulkan.cmake")
    unset(NSS_VK_HEADERS_ONLY)
    set(_nss_cuda_vulkan_include "${nss_vulkan_headers_SOURCE_DIR}/include")
  endif()
  set_source_files_properties(runtime/vs_api43.cpp PROPERTIES COMPILE_DEFINITIONS VS_USE_API_43)
  message(STATUS "NSSFactory CUDA: R81 GPU-frame frontend for all filters")
else()
  message(STATUS "NSSFactory CUDA: no R81 VSVulkan4.h, built without VapourSynth GPU frames")
endif()

# Optional cuSolverDx (MathDx package root, the directory holding include/
# and lib/: nvidia/mathdx/<version>): the eigen steps of NCSR's groups of 17
# to 32 and of TWSC's caps of 17 to 32 run heev (docs/cuda-tools-all-20261017.md,
# docs/cuda-r2-gaps-20261019.md T20). The library is linked as LTO IR, so
# ncsr/kernels.cu and twsc/kernels.cu are compiled on their own with separable
# compilation and device-linked with -dlto; every other kernel keeps the
# whole-program build.
set(NSS_CUDA_MATHDX "" CACHE PATH "MathDx package root for cuSolverDx (empty: off)")
set(NSS_CUDA_CORE_SOURCES ${NSS_CUDA_CLASSIFIED})
if(NSS_CUDA_MATHDX)
  set(_nss_dx_fatbin "${NSS_CUDA_MATHDX}/lib/libcusolverdx.fatbin")
  set(_nss_dx_library "${NSS_CUDA_MATHDX}/lib/libcusolverdx.a")
  if(NOT EXISTS "${NSS_CUDA_MATHDX}/include/cusolverdx.hpp")
    message(FATAL_ERROR "NSS_CUDA_MATHDX: no include/cusolverdx.hpp under ${NSS_CUDA_MATHDX}")
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    if(NOT EXISTS "${_nss_dx_library}")
      message(FATAL_ERROR "NSS_CUDA_MATHDX: no lib/libcusolverdx.a under ${NSS_CUDA_MATHDX}")
    endif()
    set(_nss_dx_link "${_nss_dx_library}")
  else()
    if(NOT EXISTS "${_nss_dx_fatbin}")
      message(FATAL_ERROR "NSS_CUDA_MATHDX: no lib/libcusolverdx.fatbin under ${NSS_CUDA_MATHDX}")
    endif()
    set(_nss_dx_link "${_nss_dx_fatbin}")
  endif()
  list(REMOVE_ITEM NSS_CUDA_CORE_SOURCES ncsr/kernels.cu twsc/kernels.cu)
  add_library(nss_cuda_solverdx STATIC ncsr/kernels.cu twsc/kernels.cu)
  set_target_properties(nss_cuda_solverdx PROPERTIES
    CUDA_ARCHITECTURES "${NSS_CUDA_ARCH_LIST}"
    CUDA_RUNTIME_LIBRARY None
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
  target_compile_options(nss_cuda_solverdx PRIVATE "${NSS_CUDA_THREADS_OPTION}")
  target_include_directories(nss_cuda_solverdx PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.." "${NSS_CUDA_MATHDX}/include" "${NSS_CUDA_MATHDX}/external/cutlass/include")
  target_compile_definitions(nss_cuda_solverdx PRIVATE NSS_CUDA_SOLVERDX=1)
  if(CMAKE_VERSION VERSION_LESS 3.25)
    message(FATAL_ERROR "NSS_CUDA_MATHDX needs CMake 3.25 or newer (CUDA link-time optimization)")
  endif()
  set_target_properties(nss_cuda_solverdx PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  target_link_options(nss_cuda_solverdx PRIVATE $<DEVICE_LINK:${_nss_dx_link}>)
  target_link_libraries(nss_cuda_solverdx PUBLIC nss_frontend CUDA::cudart_static)
  message(STATUS "NSSFactory CUDA: cuSolverDx from ${NSS_CUDA_MATHDX} (NCSR and TWSC eigen steps)")
endif()

# nss_cuda_core: runtime + all device code, static so tests/cuda can link it.
add_library(nss_cuda_core STATIC ${NSS_CUDA_RUNTIME_SOURCES} ${NSS_CUDA_CORE_SOURCES})
set_target_properties(nss_cuda_core PROPERTIES
  CUDA_ARCHITECTURES "${NSS_CUDA_ARCH_LIST}"
  CUDA_RUNTIME_LIBRARY None
  POSITION_INDEPENDENT_CODE ON
  CUDA_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(nss_cuda_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_options(nss_cuda_core PRIVATE "${NSS_CUDA_THREADS_OPTION}")
# Only the (host-compiled) classifier needs the list; nvcc would split a
# comma-separated -D value into several macros.
set_source_files_properties(runtime/device.cpp PROPERTIES COMPILE_DEFINITIONS
  "NSS_CUDA_ARCH_STRING=\"${NSS_CUDA_ARCH_STRING}\";NSS_CUDA_CUBIN_ARCHS=${NSS_CUDA_CUBIN_ARCHS_CSV};NSS_CUDA_PTX_ARCHS=${NSS_CUDA_PTX_ARCHS_CSV}")
target_link_libraries(nss_cuda_core PUBLIC nss_frontend nss_gpuhost CUDA::cudart_static)
if(NSS_CUDA_GPU_FRAMES)
  target_compile_definitions(nss_cuda_core PUBLIC NSS_CUDA_GPU_FRAMES=1)
  target_include_directories(nss_cuda_core SYSTEM PRIVATE "${_nss_cuda_vulkan_include}")
else()
  target_compile_definitions(nss_cuda_core PUBLIC NSS_CUDA_GPU_FRAMES=0)
endif()
if(NSS_CUDA_MATHDX)
  target_link_libraries(nss_cuda_core PUBLIC nss_cuda_solverdx)
endif()

# Fatbin compression (nvcc 12.8+). "size" made the four-architecture plugin
# 90 MB -> 20 MB for about 5 ms more on the first frame (lazy loading;
# docs/cuda-tools-all-20261017.md N15). "default" leaves nvcc's choice.
set(NSS_CUDA_COMPRESS "size" CACHE STRING "nvcc --compress-mode: size, balance, speed, none or default")
set_property(CACHE NSS_CUDA_COMPRESS PROPERTY STRINGS size balance speed none default)
if(NOT NSS_CUDA_COMPRESS STREQUAL "default")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    target_compile_options(nss_cuda_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=${NSS_CUDA_COMPRESS}>)
    if(NSS_CUDA_MATHDX)
      target_compile_options(nss_cuda_solverdx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=${NSS_CUDA_COMPRESS}>)
      target_link_options(nss_cuda_solverdx PRIVATE $<DEVICE_LINK:--compress-mode=${NSS_CUDA_COMPRESS}>)
    endif()
  else()
    message(STATUS "NSSFactory CUDA: nvcc ${CMAKE_CUDA_COMPILER_VERSION} has no --compress-mode; fatbins use its default")
  endif()
endif()

# VapourSynth nodes, one per filter (docs/cuda-plan.md phase order).
add_library(nss_cuda SHARED
  plugin.cpp
  common/group_driver.cpp
  bm3d/filter.cpp
  bm4d/filter.cpp
  da3d/filter.cpp
  lssc/filter.cpp
  mcwnnm/filter.cpp
  ncsr/filter.cpp
  common/image_filter.cpp
  nlm/filter.cpp
  pnlm/filter.cpp
  wnnm/filter.cpp
)
set_target_properties(nss_cuda PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "nss_cuda"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(nss_cuda PRIVATE "NSS_VERSION_STRING=\"${NSS_GIT_DESCRIBE}\"")
target_link_libraries(nss_cuda PRIVATE nss_cuda_core VapourSynth::VapourSynth)
