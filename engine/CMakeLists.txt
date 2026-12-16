cmake_minimum_required(VERSION 3.24)
# NEO_CPU_ONLY: no CUDA at all, for machines without a card or a toolkit (the GitHub tests): only the CPU-only libraries and
# programs below. The engine itself needs CUDA; this does not build it.
option(NEO_CPU_ONLY "only the parts that build without CUDA" OFF)
if(NEO_CPU_ONLY)
  project(solo_p100 LANGUAGES C CXX)
else()
  project(solo_p100 LANGUAGES C CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60)
endif()
# -ftz=false: the lane-sliced kernels (ls.cuh) read quant fields as denormal floats; never --use_fast_math
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -ftz=false")
# NEO_PORTABLE: one library that runs on other machines (the release file and ./neo setup --build): the CUDA runtime,
# libstdc++ and libgcc linked in, and no line info (it would carry this machine's paths)
option(NEO_PORTABLE "self-contained engine library" OFF)
if(NEO_PORTABLE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=")
else()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

if(NEO_CPU_ONLY)
  # constrained output (constrain.cpp and its C API), the same code as in libneo.so: server/tests/test_constrain.py
  # loads it as the engine library
  add_library(neo_constrain SHARED src/constrain.cpp src/constrain_api.cpp)
  target_include_directories(neo_constrain PRIVATE src)
  add_executable(bench_constrain tests/bench_constrain.cpp src/constrain.cpp)
  target_include_directories(bench_constrain PRIVATE src)
  return()
endif()

find_package(CUDAToolkit REQUIRED)

# llama.cpp tree, for the reference tests and tools only (the engine does not link it)
set(LLAMA_DIR "" CACHE PATH "llama.cpp source+build tree (optional; built with -DBUILD_SHARED_LIBS=ON)")

set(NEO_SRC
  src/gguf.cpp
  src/mem.cpp
  src/scratch.cpp
  src/vision.cpp
  src/vision_kernels.cpp
  src/vision_kernels512.cpp
  src/matvec.cu
  src/ops.cu
  src/gemm.cu
  src/gemmn_a.cu
  src/gemmn_b.cu
  src/gemmn_c.cu
  src/gemmn_d.cu
  src/attnc.cu
  src/gemmc_a.cu
  src/gemmc_b.cu
  src/gemmc_c.cu
  src/gemms.cu
  src/idx.cu
  src/kvs.cu
  src/pages.cpp
  src/disk.cpp
  src/sample.cu
  src/gen.cpp
  src/constrain.cpp
  src/model.cu
)
add_library(solo STATIC ${NEO_SRC})
# NEO_TIMING=ON: the engine's timing hooks for engine/tests/bench_steps (off by default: not in the server's library)
option(NEO_TIMING "build the step-cost bench and its timing hooks" OFF)
if(NEO_TIMING)
  target_compile_definitions(solo PUBLIC NEO_TIMING)
endif()
# libwebp's decoder (third_party/libwebp, unchanged, decoder files only), for WebP images. Plain C at the baseline of the
# target (SSE2 on x86-64): its SSE4.1 paths stay off, so the release library still runs on any 64-bit machine.
file(GLOB WEBP_SRC third_party/libwebp/src/dec/*.c third_party/libwebp/src/dsp/*.c third_party/libwebp/src/utils/*.c)
add_library(webpdec STATIC ${WEBP_SRC})
target_include_directories(webpdec PUBLIC third_party/libwebp)
set_target_properties(webpdec PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_compile_options(webpdec PRIVATE -O2 -w)
target_link_libraries(solo PUBLIC webpdec)
# The vision encoder is the one part that wants AVX2: it is plain CPU code, and the rest of the engine is CUDA. The library
# stays generic x86-64 (the release file must run on any 64-bit machine), so the AVX2 kernels live in their own translation
# unit, compiled with -mavx2 -mfma, and vision.cpp picks them at run time when the CPU has them.
set_source_files_properties(src/vision_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
# and at AVX-512, used only when the CPU has it (picked at run time too)
set_source_files_properties(src/vision_kernels512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mfma;-O3")
target_include_directories(solo PUBLIC src)
if(NEO_PORTABLE)
  target_link_libraries(solo PUBLIC CUDA::cudart_static)
  target_link_options(solo PUBLIC -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
else()
  target_link_libraries(solo PUBLIC CUDA::cudart)
endif()
set_target_properties(solo PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)

add_executable(neo_cli tools/neo_cli.cpp)
target_link_libraries(neo_cli PRIVATE solo)
# its name before 0.8.0, kept for 0.8 and 0.9 (a copy, so scripts that run it by that name keep working)
add_custom_command(TARGET neo_cli POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:neo_cli>
                   $<TARGET_FILE_DIR:neo_cli>/solo_cli VERBATIM)

# reference tests against ggml
if(LLAMA_DIR AND EXISTS "${LLAMA_DIR}/build/bin/libggml-base.so")
  add_executable(test_quant tests/test_quant.cu)
  target_include_directories(test_quant PRIVATE ${LLAMA_DIR}/ggml/include)
  target_link_directories(test_quant PRIVATE ${LLAMA_DIR}/build/bin)
  target_link_libraries(test_quant PRIVATE solo ggml-base ggml-cpu)
  set_target_properties(test_quant PROPERTIES BUILD_RPATH "${LLAMA_DIR}/build/bin")

  add_executable(ref_llama tools/ref_llama.cpp)
  target_include_directories(ref_llama PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
  target_link_directories(ref_llama PRIVATE ${LLAMA_DIR}/build/bin)
  target_link_libraries(ref_llama PRIVATE llama ggml ggml-base)
  set_target_properties(ref_llama PROPERTIES BUILD_RPATH "${LLAMA_DIR}/build/bin;${CUDAToolkit_LIBRARY_DIR}")
  # the image references: llama.cpp's encoder stage by stage, and its text model on an image prompt
  foreach(t ref_mtmd dump_tensors)
    if(t STREQUAL ref_mtmd)
      add_executable(${t} tools/ref_mtmd.cpp)
    else()
      add_executable(${t} tests/dump_tensors.cpp)
    endif()
    target_include_directories(${t} PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/tools/mtmd
                               ${LLAMA_DIR}/tools/mtmd/debug)
    target_link_directories(${t} PRIVATE ${LLAMA_DIR}/build/bin)
    target_link_libraries(${t} PRIVATE mtmd llama ggml ggml-base)
    set_target_properties(${t} PROPERTIES BUILD_RPATH "${LLAMA_DIR}/build/bin;${CUDAToolkit_LIBRARY_DIR}")
  endforeach()
endif()

add_executable(bench_mv tests/bench_mv.cu)
target_link_libraries(bench_mv PRIVATE solo)
add_executable(bench_xe tests/bench_xe.cu)
target_link_libraries(bench_xe PRIVATE solo)
add_executable(bench_moe tests/bench_moe.cu)
target_link_libraries(bench_moe PRIVATE solo)

add_library(solo_api SHARED src/api.cpp src/constrain_api.cpp)
target_link_libraries(solo_api PRIVATE solo)
# libneo.so; libsolo_api.so (its name before 0.8.0) stays as a link to it for 0.8 and 0.9
set_target_properties(solo_api PROPERTIES OUTPUT_NAME neo)
add_custom_command(TARGET solo_api POST_BUILD COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:solo_api>
                   $<TARGET_FILE_DIR:solo_api>/libsolo_api.so VERBATIM)
# libwebp marks its API for export; it stays inside, so a program that loads its own libwebp next to this one is not confused
target_link_options(solo_api PRIVATE "-Wl,--exclude-libs,libwebpdec.a")
add_executable(bench_ls tests/bench_ls.cu)
target_link_libraries(bench_ls PRIVATE solo)
add_executable(test_ls tests/test_ls.cu)
target_link_libraries(test_ls PRIVATE solo)
add_executable(bench_hc tests/bench_hc.cu)
target_link_libraries(bench_hc PRIVATE solo)

# sampler check against the exact softmax (bench/samp_check.py)
add_executable(test_sample tests/test_sample.cu)
target_link_libraries(test_sample PRIVATE solo)
# logprobs against the CPU's log-softmax of the logits
add_executable(test_logprobs tests/test_logprobs.cu)
target_link_libraries(test_logprobs PRIVATE solo)
add_executable(bench_gh tests/bench_gh.cu)
target_link_libraries(bench_gh PRIVATE solo)
add_executable(bench_attn tests/bench_attn.cu)
target_link_libraries(bench_attn PRIVATE solo)
add_executable(bench_gc tests/bench_gc.cu)
target_link_libraries(bench_gc PRIVATE solo)
add_executable(test_restore tests/test_restore.cu)
target_link_libraries(test_restore PRIVATE solo)
add_executable(bench_tail tests/bench_tail.cu)
target_link_libraries(bench_tail PRIVATE solo)

# Phase 0 of the multi-card plan (docs/UNITY-PLAN.md): one pinned page, two cards, one process
add_executable(test_shared_store tests/test_shared_store.cu)
target_link_libraries(test_shared_store PRIVATE solo)

# Phase 2: a conversation parked on one card, handed to another, continued bit-identically. Loads the C API, so it tests
# exactly what the server calls.
add_executable(test_multi_ctx tests/test_multi_ctx.cu)
target_link_libraries(test_multi_ctx PRIVATE ${CMAKE_DL_LIBS})

# The same prompt and seed through two engine libraries: the regression check for the per-model scratch (plan section 9.3)
add_executable(cmp_lib tests/cmp_lib.cu)
target_link_libraries(cmp_lib PRIVATE ${CMAKE_DL_LIBS})

# The store sizes computed from the model file must be exactly what the loaded model uses (the pool makes the store first)
add_executable(test_store_sizes tests/test_store_sizes.cu)
target_link_libraries(test_store_sizes PRIVATE ${CMAKE_DL_LIBS})

# The CPU vision encoder on its own: token grid, time, and a checksum to compare against llama.cpp's mtmd
add_executable(test_vision tests/test_vision.cpp)
target_link_libraries(test_vision PRIVATE solo)

# An image through the encoder into the text model, end to end (compared with llama.cpp's llama-mtmd-cli)
add_executable(test_vision_text tests/test_vision_text.cpp)
target_link_libraries(test_vision_text PRIVATE solo ${CMAKE_DL_LIBS})

if(NEO_TIMING)
  add_executable(bench_steps tests/bench_steps.cu)
  target_link_libraries(bench_steps PRIVATE solo)
endif()
# one dense matrix through the decode kernels at 1..16 columns (kernel tuning)
add_executable(bench_mvw tests/bench_mvw.cu)
target_link_libraries(bench_mvw PRIVATE solo)
# teacher-forced quality of one forward path (window size, switches) against a stored reference path
add_executable(path_kl tests/path_kl.cu)
target_link_libraries(path_kl PRIVATE solo)
# constrained output: the CPU cost of checks and masks, and their consistency (server/tests/test_constrain.py)
add_executable(bench_constrain tests/bench_constrain.cpp)
target_link_libraries(bench_constrain PRIVATE solo)
