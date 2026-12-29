# SPDX-License-Identifier: GPL-2.0-only
# CUDA backend tests (label "cuda"). Tests that need a GPU exit 77 (skip)
# without a CUDA device. Host-side checks run on GPU-less machines too.

# DA3D launch capacity arithmetic is host-only and runs without a device.
add_executable(test_cuda_da3d_shared_capacity test_da3d_shared_capacity.cpp)
target_include_directories(test_cuda_da3d_shared_capacity PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_features(test_cuda_da3d_shared_capacity PRIVATE cxx_std_17)
add_test(NAME test_cuda_da3d_shared_capacity COMMAND test_cuda_da3d_shared_capacity)
set_tests_properties(test_cuda_da3d_shared_capacity PROPERTIES LABELS cuda)

add_executable(test_cuda_schedule test_cuda_schedule.cpp)
target_include_directories(test_cuda_schedule PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_features(test_cuda_schedule PRIVATE cxx_std_17)
add_test(NAME test_cuda_schedule COMMAND test_cuda_schedule)
set_tests_properties(test_cuda_schedule PROPERTIES LABELS cuda)

# Primitive tests compare against the CPU kernels, so they need the CPU tree.
if(TARGET nss_cpu)
  add_executable(test_cuda_match test_cuda_match.cpp)
  target_link_libraries(test_cuda_match PRIVATE nss_cuda_core nss_cpu)
  target_include_directories(test_cuda_match PRIVATE "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src")
  add_test(NAME test_cuda_match COMMAND test_cuda_match)
  set_tests_properties(test_cuda_match PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
endif()

# Kernel timing of the exact spatial matchers (not a test).
add_executable(bench_cuda_match bench_cuda_match.cpp)
target_link_libraries(bench_cuda_match PRIVATE nss_cuda_core)
target_include_directories(bench_cuda_match PRIVATE "${PROJECT_SOURCE_DIR}/src")

foreach(test test_cuda_aggregate test_cuda_runtime test_cuda_slot_pool)
  add_executable(${test} ${test}.cpp)
  target_link_libraries(${test} PRIVATE nss_cuda_core)
  add_test(NAME ${test} COMMAND ${test})
  set_tests_properties(${test} PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
endforeach()

# The device DCT codelets are copies of the CPU's generated files (src/cuda
# may not include src/cpu); regenerating one side must not leave them apart.
foreach(n 12 16 32 64)
  foreach(direction fwd inv)
    add_test(NAME test_cuda_codelet_${direction}_n${n}
             COMMAND ${CMAKE_COMMAND} -E compare_files
                     "${PROJECT_SOURCE_DIR}/src/cpu/bm/dct_codelet_${direction}_n${n}_is8.hpp"
                     "${PROJECT_SOURCE_DIR}/src/cuda/bm3d/dct_codelet_${direction}_n${n}_is8.hpp")
    set_tests_properties(test_cuda_codelet_${direction}_n${n} PROPERTIES LABELS cuda)
  endforeach()
endforeach()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(NOT Python3_Interpreter_FOUND)
  message(WARNING "Python3 interpreter unavailable: CUDA plugin tests are not registered")
  return()
endif()

# Exhaustive interval check for shifted NLM map writes, including wholly
# out-of-bounds tiles that would otherwise race on a clamped border.
add_test(NAME test_cuda_nlm_map_ownership
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_map_ownership.py")
set_tests_properties(test_cuda_nlm_map_ownership PROPERTIES LABELS cuda)

set(NSS_CUDA_PLUGIN "$<TARGET_FILE:nss_cuda>")
set(_format16_args --plugin "${NSS_CUDA_PLUGIN}" --ns nss_cuda)
if(TARGET nss)
  list(APPEND _format16_args --cpu "$<TARGET_FILE:nss>")
endif()
add_test(NAME test_cuda_format16
         COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/test_gpu_format16.py" ${_format16_args})
set_tests_properties(test_cuda_format16 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME test_cuda_backend
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_backend.py" --plugin "${NSS_CUDA_PLUGIN}")
add_test(NAME test_cuda_backend_forced_jit
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_backend.py" --plugin "${NSS_CUDA_PLUGIN}" --force-jit)
set_tests_properties(test_cuda_backend_forced_jit PROPERTIES ENVIRONMENT "CUDA_FORCE_PTX_JIT=1")
# D14 parity against the CPU golden. Filters still pending in docs/cuda-plan.md
# are expected to be missing; each phase removes the filters it delivers.
# VAggregate is the CPU's alone: every temporal nss_cuda filter rolls itself,
# and legacy output from the device is reduced with nss.VAggregate.
set(NSS_CUDA_PENDING_FILTERS "")
add_test(NAME test_cuda_plugin_interface
         COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/test_plugin_interface.py"
                 --plugin "${NSS_CUDA_PLUGIN}" --namespace nss_cuda
                 --backend-args device_id,num_streams --expect-missing "${NSS_CUDA_PENDING_FILTERS}"
                 --cpu-only VAggregate
                 --default-temporal rolling --rolling-cache adaptive)
set_tests_properties(test_cuda_backend test_cuda_backend_forced_jit test_cuda_plugin_interface PROPERTIES
  LABELS cuda SKIP_RETURN_CODE 77)
if(NSS_CUDA_GPU_FRAMES)
  set(NSS_CUDA_GPU_FRAMES_PYTHON "" CACHE STRING "Python with VapourSynth R81 for test_cuda_gpu_frames_r81 (optional)")
  add_test(NAME test_cuda_gpu_frames
           COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_gpu_frames.py" --cuda "${NSS_CUDA_PLUGIN}")
  set_tests_properties(test_cuda_gpu_frames PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
  if(NSS_CUDA_GPU_FRAMES_PYTHON)
    add_test(NAME test_cuda_format16_resident
             COMMAND ${NSS_CUDA_GPU_FRAMES_PYTHON} "${PROJECT_SOURCE_DIR}/tests/test_gpu_format16.py"
                     ${_format16_args} --gpu)
    set_tests_properties(test_cuda_format16_resident PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_test(NAME test_cuda_gpu_frames_r81
             COMMAND ${NSS_CUDA_GPU_FRAMES_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_gpu_frames.py"
                     --cuda "${NSS_CUDA_PLUGIN}")
    set_tests_properties(test_cuda_gpu_frames_r81 PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
  endif()
endif()
# Short create/free soak over every filter (device errors, memory growth).
add_test(NAME test_cuda_stress
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/stress_cuda.py" --cuda "${NSS_CUDA_PLUGIN}"
                 --cycles 6 --frames 12)
set_tests_properties(test_cuda_stress PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
# Rolling against legacy + VAggregate; BM3D, WNNM, MCWNNM and NCSR roll on the device.
add_test(NAME test_cuda_temporal_rolling
         COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/test_temporal_rolling.py"
                 --plugin "${NSS_CUDA_PLUGIN}" --namespace nss_cuda --native-rolling BM3D,WNNM,MCWNNM,NCSR
                 --default-mode rolling)
set_tests_properties(test_cuda_temporal_rolling PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
# NLH and TWSC rolling against their legacy output reduced, bit for bit, in
# every request order, chunk size and stream count.
add_test(NAME test_cuda_image_rolling
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_image_rolling.py" --cuda "${NSS_CUDA_PLUGIN}")
set_tests_properties(test_cuda_image_rolling PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
# BM4D requests in any order (seeks, shuffles, repeats; at the smallest limit
# too): no wait cycle, no limit exceeded, bit for bit the sequential render.
add_test(NAME test_cuda_bm4d_order
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_bm4d_order.py" --cuda "${NSS_CUDA_PLUGIN}")
set_tests_properties(test_cuda_bm4d_order PROPERTIES LABELS cuda SKIP_RETURN_CODE 77 TIMEOUT 1800)
# BM3D final=1 against the two calls it stands for, bit for bit.
add_test(NAME test_cuda_bm3d_final
         COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/test_bm3d_final.py"
                 --plugin "${NSS_CUDA_PLUGIN}" --namespace nss_cuda)
set_tests_properties(test_cuda_bm3d_final PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
# Live CPU-vs-GPU filter checks need the CPU plugin as the reference.
if(TARGET nss)
  add_test(NAME test_cuda_ncsr_variance_plugin
           COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tests/test_ncsr_variance_plugin.py"
                   --plugin "${NSS_CUDA_PLUGIN}" --namespace nss_cuda --cpu "$<TARGET_FILE:nss>")
  set_tests_properties(test_cuda_ncsr_variance_plugin PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
  foreach(filter bm3d nlm wnnm mcwnnm ncsr nlh twsc lssc da3d bm4d pnlm)
    add_test(NAME test_cuda_${filter}_live
             COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_cuda_${filter}_live.py"
                     --cpu "$<TARGET_FILE:nss>" --cuda "${NSS_CUDA_PLUGIN}")
    set_tests_properties(test_cuda_${filter}_live PROPERTIES LABELS cuda SKIP_RETURN_CODE 77)
  endforeach()
endif()
