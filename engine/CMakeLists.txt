cmake_minimum_required(VERSION 3.24)
# NEO_CPU_ONLY: no CUDA at all, for machines without a card or a toolkit (the GitHub tests): only the CPU-only libraries and
# programs below. The engine itself needs CUDA; this does not build it.
option(NEO_CPU_ONLY "only the parts that build without CUDA" OFF)
if(NEO_CPU_ONLY)
  project(project_neo LANGUAGES C CXX)
else()
  project(project_neo LANGUAGES C CXX CUDA)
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
  add_executable(test_iq1s tests/test_iq1s.cpp)
  add_executable(bench_constrain tests/bench_constrain.cpp src/constrain.cpp)
  target_include_directories(bench_constrain PRIVATE src)
  # damaged model files and stored conversations
  find_package(Threads REQUIRED)
  add_executable(test_files tests/test_files.cpp src/gguf.cpp src/disk.cpp)
  target_compile_definitions(test_files PRIVATE NEO_CPU_ONLY)
  target_include_directories(test_files PRIVATE src)
  target_link_libraries(test_files PRIVATE Threads::Threads)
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
  src/vision_gpu.cu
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
  src/gemmc_d.cu
  src/gemms.cu
  src/idx.cu
  src/kvs.cu
  src/experts.cu
  src/exlow.cu
  src/mixj.cu
  src/exhalf.cu
  src/exwhole.cu
  src/pages.cpp
  src/disk.cpp
  src/sample.cu
  src/gen.cpp
  src/gate.cpp
  src/constrain.cpp
  src/duo.cu
  src/model.cu
)
add_library(neo STATIC ${NEO_SRC})
# NEO_TIMING=ON: the engine's timing hooks for engine/tests/bench_steps (off by default: not in the server's library)
option(NEO_TIMING "build the step-cost bench and its timing hooks" OFF)
if(NEO_TIMING)
  target_compile_definitions(neo PUBLIC NEO_TIMING)
endif()
# libwebp's decoder (third_party/libwebp, unchanged, decoder files only), for WebP images. Plain C at the baseline of the
# target (SSE2 on x86-64): its SSE4.1 paths stay off, so the release library still runs on any 64-bit machine.
file(GLOB WEBP_SRC third_party/libwebp/src/dec/*.c third_party/libwebp/src/dsp/*.c third_party/libwebp/src/utils/*.c)
add_library(webpdec STATIC ${WEBP_SRC})
target_include_directories(webpdec PUBLIC third_party/libwebp)
set_target_properties(webpdec PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_compile_options(webpdec PRIVATE -O2 -w)
target_link_libraries(neo PUBLIC webpdec)
# The vision encoder is the one part that wants AVX2: it is plain CPU code, and the rest of the engine is CUDA. The library
# stays generic x86-64 (the release file must run on any 64-bit machine), so the AVX2 kernels live in their own translation
# unit, compiled with -mavx2 -mfma, and vision.cpp picks them at run time when the CPU has them.
set_source_files_properties(src/vision_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
# and at AVX-512, used only when the CPU has it (picked at run time too)
set_source_files_properties(src/vision_kernels512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mfma;-O3")
target_include_directories(neo PUBLIC src)
if(NEO_PORTABLE)
  target_link_libraries(neo PUBLIC CUDA::cudart_static)
  target_link_options(neo PUBLIC -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
else()
  target_link_libraries(neo PUBLIC CUDA::cudart)
endif()
set_target_properties(neo PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)

add_executable(neo_cli tools/neo_cli.cpp)
target_link_libraries(neo_cli PRIVATE neo)

# reference tests against ggml
if(LLAMA_DIR AND EXISTS "${LLAMA_DIR}/build/bin/libggml-base.so")
  add_executable(test_quant tests/test_quant.cu)
  target_include_directories(test_quant PRIVATE ${LLAMA_DIR}/ggml/include)
  target_link_directories(test_quant PRIVATE ${LLAMA_DIR}/build/bin)
  target_link_libraries(test_quant PRIVATE neo ggml-base ggml-cpu)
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
target_link_libraries(bench_mv PRIVATE neo)
add_executable(bench_xe tests/bench_xe.cu)
target_link_libraries(bench_xe PRIVATE neo)
add_executable(bench_moe tests/bench_moe.cu)
target_link_libraries(bench_moe PRIVATE neo)

add_library(neo_api SHARED src/api.cpp src/constrain_api.cpp)
target_link_libraries(neo_api PRIVATE neo)
# libneo.so
set_target_properties(neo_api PROPERTIES OUTPUT_NAME neo)
# libwebp marks its API for export; it stays inside, so a program that loads its own libwebp next to this one is not confused
target_link_options(neo_api PRIVATE "-Wl,--exclude-libs,libwebpdec.a")
add_executable(bench_ls tests/bench_ls.cu)
target_link_libraries(bench_ls PRIVATE neo)
add_executable(test_ls tests/test_ls.cu)
target_link_libraries(test_ls PRIVATE neo)
add_executable(bench_hc tests/bench_hc.cu)
target_link_libraries(bench_hc PRIVATE neo)

# sampler check against the exact softmax (bench/samp_check.py)
add_executable(test_sample tests/test_sample.cu)
target_link_libraries(test_sample PRIVATE neo)
# logprobs against the CPU's log-softmax of the logits
add_executable(test_logprobs tests/test_logprobs.cu)
target_link_libraries(test_logprobs PRIVATE neo)
add_executable(bench_gh tests/bench_gh.cu)
target_link_libraries(bench_gh PRIVATE neo)
add_executable(bench_attn tests/bench_attn.cu)
target_link_libraries(bench_attn PRIVATE neo)
# what a P100 (the 12 GB card, too) can do, without a model
add_executable(p100_check tools/p100_check.cu)
target_link_libraries(p100_check PRIVATE neo)
add_executable(test_iq1s tests/test_iq1s.cpp)
add_executable(bench_gc tests/bench_gc.cu)
target_link_libraries(bench_gc PRIVATE neo)
add_executable(test_restore tests/test_restore.cu)
target_link_libraries(test_restore PRIVATE neo)
add_executable(bench_tail tests/bench_tail.cu)
target_link_libraries(bench_tail PRIVATE neo)
add_executable(over_lab tests/over_lab.cu)
target_link_libraries(over_lab PRIVATE neo)
add_executable(dec_lab tests/dec_lab.cu)
target_link_libraries(dec_lab PRIVATE neo)
add_executable(test_best tests/test_best.cu)
target_link_libraries(test_best PRIVATE neo)
add_executable(depth_lab tests/depth_lab.cu)
target_link_libraries(depth_lab PRIVATE neo)
add_executable(stay_lab tests/stay_lab.cu)
target_link_libraries(stay_lab PRIVATE neo)
add_executable(code_lab tests/code_lab.cu)
target_link_libraries(code_lab PRIVATE neo)
add_executable(exone_lab tests/exone_lab.cu)
target_link_libraries(exone_lab PRIVATE neo)
add_executable(exone_laba tests/exone_lab.cu)
target_link_libraries(exone_laba PRIVATE neo)
target_compile_definitions(exone_laba PRIVATE XO_MASK=1)
add_executable(ahead_lab tests/ahead_lab.cu)
target_link_libraries(ahead_lab PRIVATE neo)
add_executable(mix_lab tests/mix_lab.cu)
target_link_libraries(mix_lab PRIVATE neo)
add_executable(mix2_lab tests/mix2_lab.cu)
target_link_libraries(mix2_lab PRIVATE neo)
add_executable(mix2_labt tests/mix2_lab.cu)
target_link_libraries(mix2_labt PRIVATE neo)
target_compile_definitions(mix2_labt PRIVATE HCT_TS)
add_executable(mix_lab0 tests/mix_lab.cu)
target_link_libraries(mix_lab0 PRIVATE neo)
target_compile_definitions(mix_lab0 PRIVATE FLOW_ORDER=0)
add_executable(mix_labt tests/mix_lab.cu)
target_link_libraries(mix_labt PRIVATE neo)
target_compile_definitions(mix_labt PRIVATE HCT_TS)

# Phase 0 of the multi-card plan (docs/UNITY-PLAN.md): one pinned page, two cards, one process
add_executable(test_shared_store tests/test_shared_store.cu)
target_link_libraries(test_shared_store PRIVATE neo)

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
target_link_libraries(test_vision PRIVATE neo)
add_executable(test_vision_gpu tests/test_vision_gpu.cu)
target_link_libraries(test_vision_gpu PRIVATE neo)

# An image through the encoder into the text model, end to end (compared with llama.cpp's llama-mtmd-cli)
add_executable(test_vision_text tests/test_vision_text.cpp)
target_link_libraries(test_vision_text PRIVATE neo ${CMAKE_DL_LIBS})

if(NEO_TIMING)
  add_executable(bench_steps tests/bench_steps.cu)
  target_link_libraries(bench_steps PRIVATE neo)
endif()
# one dense matrix through the decode kernels at 1..16 columns (kernel tuning)
add_executable(bench_mvw tests/bench_mvw.cu)
target_link_libraries(bench_mvw PRIVATE neo)
# several conversations on one card: exactness of shared steps and interrupted prompt chunks, and their cost
add_executable(test_slots tests/test_slots.cu)
target_link_libraries(test_slots PRIVATE neo)
# teacher-forced quality of one forward path (window size, switches) against a stored reference path
add_executable(kq_bench tests/kq_bench.cu)
target_link_libraries(kq_bench PRIVATE neo)
add_executable(kq_lab tests/kq_lab.cu)
target_link_libraries(kq_lab PRIVATE neo)
add_executable(kw_lab tests/kw_lab.cu)
target_link_libraries(kw_lab PRIVATE neo)
add_executable(sw_lab tests/sw_lab.cu)
target_link_libraries(sw_lab PRIVATE neo)
add_executable(gw_lab tests/gw_lab.cu)
target_link_libraries(gw_lab PRIVATE neo)
add_executable(duo_dump tests/duo_dump.cu)
target_link_libraries(duo_dump PRIVATE neo)
add_executable(path_kl tests/path_kl.cu)
target_link_libraries(path_kl PRIVATE neo)
# constrained output: the CPU cost of checks and masks, and their consistency (server/tests/test_constrain.py)
add_executable(bench_constrain tests/bench_constrain.cpp)
target_link_libraries(bench_constrain PRIVATE neo)
add_executable(gc_lab tests/gc_lab.cu)
target_link_libraries(gc_lab PRIVATE neo)
add_executable(len_dump tests/len_dump.cu)
target_link_libraries(len_dump PRIVATE neo)
