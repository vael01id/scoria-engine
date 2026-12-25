cmake_minimum_required(VERSION 3.20)
project(scoria LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(
        /std:c11
        $<$<NOT:$<CONFIG:Debug>>:/O2>
        /arch:AVX2
        /W4
        /utf-8
        /D_CRT_SECURE_NO_WARNINGS
    )
else()
    add_compile_options(-O2 -mavx2 -mfma -mf16c -Wall -Wextra)
endif()

# Phase 1: GGUF index audit
add_executable(test_gguf_audit
    src/gguf_index.c
    tests/test_gguf_audit.c
)
target_include_directories(test_gguf_audit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
if(WIN32)
    target_link_libraries(test_gguf_audit PRIVATE kernel32)
endif()

# Phase 1: GPT-2 BPE tokenizer
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tokenizer.c")
    add_executable(test_tokenizer
        src/tokenizer.c
        tests/test_tokenizer.c
    )
    target_include_directories(test_tokenizer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_tokenizer PRIVATE kernel32)
    endif()
endif()

# Phase 2: CPU quantization kernels
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/quant_cpu.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quant_cpu.c")
    add_executable(test_quant_cpu
        src/quant_cpu.c
        tests/test_quant_cpu.c
    )
    target_include_directories(test_quant_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(NOT WIN32)
        target_link_libraries(test_quant_cpu PRIVATE m)
    endif()
endif()

# Phase 2: Full qwen4exp CPU reference engine
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_ref.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cpu_ref.c")
    add_executable(test_cpu_ref
        src/gguf_index.c
        src/quant_cpu.c
        src/cpu_ref.c
        tests/test_cpu_ref.c
    )
    target_include_directories(test_cpu_ref PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_cpu_ref PRIVATE kernel32)
    else()
        target_link_libraries(test_cpu_ref PRIVATE m pthread)
    endif()
endif()

# Phase 4: Win11 Native IoRing direct I/O benchmark
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/io_win32_ioring.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ioring_bench.c")
    add_executable(test_ioring_bench
        src/gguf_index.c
        src/io_win32_ioring.c
        tests/test_ioring_bench.c
    )
    target_include_directories(test_ioring_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_ioring_bench PRIVATE kernel32 OneCore psapi)
    endif()
endif()

# Phase 4: 3-Pool S3-FIFO expert cache tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cache_s3fifo.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cache_s3fifo.c")
    add_executable(test_cache_s3fifo
        src/cache_s3fifo.c
        tests/test_cache_s3fifo.c
    )
    target_include_directories(test_cache_s3fifo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_cache_s3fifo PRIVATE kernel32)
    endif()
endif()

# Phase 3: Vulkan 1.4 RDNA 2 Core + Compute Shaders
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_core.c"
   AND (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_bench.c"
        OR EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_kernels.c"))
    if(DEFINED ENV{VULKAN_SDK} AND EXISTS "$ENV{VULKAN_SDK}/Include/vulkan/vulkan.h")
        set(SCORIA_VULKAN_SDK "$ENV{VULKAN_SDK}")
    elseif(EXISTS "C:/VulkanSDK/1.4.363.0/Include/vulkan/vulkan.h")
        set(SCORIA_VULKAN_SDK "C:/VulkanSDK/1.4.363.0")
    else()
        message(FATAL_ERROR "Vulkan SDK not found in ENV{VULKAN_SDK} or C:/VulkanSDK/1.4.363.0")
    endif()
    file(TO_CMAKE_PATH "${SCORIA_VULKAN_SDK}" SCORIA_VULKAN_SDK)

    set(SCORIA_VK_INCLUDE "${SCORIA_VULKAN_SDK}/Include")
    set(SCORIA_VK_LIB     "${SCORIA_VULKAN_SDK}/Lib/vulkan-1.lib")
    set(SCORIA_GLSLC      "${SCORIA_VULKAN_SDK}/Bin/glslc.exe")

    file(GLOB SCORIA_ALL_GLSL CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl")
    set(SCORIA_SHADER_HDRS)
    set(SCORIA_SHADER_SRCS)
    foreach(_glsl ${SCORIA_ALL_GLSL})
        get_filename_component(_fname "${_glsl}" NAME)
        if(_fname MATCHES "^common_")
            list(APPEND SCORIA_SHADER_HDRS "${_glsl}")
        else()
            file(STRINGS "${_glsl}" _has_main REGEX "void[ \t]+main[ \t]*\\(")
            if(_has_main)
                list(APPEND SCORIA_SHADER_SRCS "${_glsl}")
            else()
                list(APPEND SCORIA_SHADER_HDRS "${_glsl}")
            endif()
        endif()
    endforeach()

    set(SCORIA_SPV_OUTPUTS)
    if(SCORIA_SHADER_SRCS)
        set(SCORIA_SPV_DIR "${CMAKE_BINARY_DIR}/spv")
        file(MAKE_DIRECTORY "${SCORIA_SPV_DIR}")
        foreach(_src ${SCORIA_SHADER_SRCS})
            get_filename_component(_stem "${_src}" NAME_WE)
            set(_spv "${SCORIA_SPV_DIR}/${_stem}.spv")
            add_custom_command(
                OUTPUT "${_spv}"
                COMMAND "${SCORIA_GLSLC}" --target-env=vulkan1.3 -O -fshader-stage=compute
                        -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                        "${_src}" -o "${_spv}"
                DEPENDS "${_src}" ${SCORIA_SHADER_HDRS}
                COMMENT "Compiling GLSL ${_stem}.glsl -> spv/${_stem}.spv"
                VERBATIM
            )
            list(APPEND SCORIA_SPV_OUTPUTS "${_spv}")
        endforeach()
        set(_dn8_src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/deltanet_ckpt.glsl")
        set(_dn8_spv "${SCORIA_SPV_DIR}/deltanet_ckpt_m8.spv")
        add_custom_command(
            OUTPUT "${_dn8_spv}"
            COMMAND "${SCORIA_GLSLC}" --target-env=vulkan1.3 -O -fshader-stage=compute
                    -DDN_MAX_M=8
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    "${_dn8_src}" -o "${_dn8_spv}"
            DEPENDS "${_dn8_src}" ${SCORIA_SHADER_HDRS}
            COMMENT "Compiling GLSL deltanet_ckpt.glsl (-DDN_MAX_M=8) -> spv/deltanet_ckpt_m8.spv"
            VERBATIM
        )
        list(APPEND SCORIA_SPV_OUTPUTS "${_dn8_spv}")
        add_custom_target(scoria_shaders ALL DEPENDS ${SCORIA_SPV_OUTPUTS})
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_bench.c")
        add_executable(test_vk_bench
            src/vk_core.c
            tests/test_vk_bench.c
        )
        target_include_directories(test_vk_bench PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        target_link_libraries(test_vk_bench PRIVATE "${SCORIA_VK_LIB}")
        if(WIN32)
            target_link_libraries(test_vk_bench PRIVATE kernel32)
        endif()
        if(TARGET scoria_shaders)
            add_dependencies(test_vk_bench scoria_shaders)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_kernels.c")
        add_executable(test_vk_kernels
            src/vk_core.c
            tests/test_vk_kernels.c
        )
        target_include_directories(test_vk_kernels PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        target_link_libraries(test_vk_kernels PRIVATE "${SCORIA_VK_LIB}")
        if(WIN32)
            target_link_libraries(test_vk_kernels PRIVATE kernel32)
        endif()
        if(TARGET scoria_shaders)
            add_dependencies(test_vk_kernels scoria_shaders)
        endif()
    endif()

    # Phase 3-4: Full Vulkan RDNA 2 qwen4exp Engine vs CPU Ref
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_engine.c"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_vs_cpu.c")
        set(SCORIA_ENGINE_SRCS
            src/gguf_index.c
            src/quant_cpu.c
            src/cpu_ref.c
            src/vk_core.c
            src/io_win32_ioring.c
            src/cache_s3fifo.c
            src/reap_calib.c
            src/dflash2_loader.c
            src/dflash2_vk.c
            src/dspine2_loader.c
            src/dspine2_vk.c
            src/vk_engine.c
        )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/requant_backbone.c")
            list(APPEND SCORIA_ENGINE_SRCS src/requant_backbone.c)
        endif()

        add_executable(test_vk_vs_cpu
            ${SCORIA_ENGINE_SRCS}
            tests/test_vk_vs_cpu.c
        )
        target_include_directories(test_vk_vs_cpu PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/requant_backbone.c")
            target_compile_definitions(test_vk_vs_cpu PRIVATE SCORIA_HAS_REQUANT=1)
        endif()
        target_link_libraries(test_vk_vs_cpu PRIVATE "${SCORIA_VK_LIB}")
        if(WIN32)
            target_link_libraries(test_vk_vs_cpu PRIVATE kernel32 OneCore psapi)
        endif()
        if(TARGET scoria_shaders)
            add_dependencies(test_vk_vs_cpu scoria_shaders)
        endif()
    endif()

    # Final integrated scoria CLI + OpenAI HTTP/SSE Server
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.c"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_engine.c"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/requant_backbone.c"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/mtp_spec.c"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/http_server.c")
        add_executable(scoria
            src/gguf_index.c
            src/tokenizer.c
            src/quant_cpu.c
            src/cpu_ref.c
            src/vk_core.c
            src/io_win32_ioring.c
            src/cache_s3fifo.c
            src/requant_backbone.c
            src/reap_calib.c
            src/dflash2_loader.c
            src/dflash2_vk.c
            src/dspine2_loader.c
            src/dspine2_vk.c
            src/sam_lookup.c
            src/mtp_spec.c
            src/http_server.c
            src/vk_engine.c
            src/main.c
        )
        target_include_directories(scoria PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        target_compile_definitions(scoria PRIVATE SCORIA_HAS_REQUANT=1)
        target_link_libraries(scoria PRIVATE "${SCORIA_VK_LIB}")
        if(WIN32)
            target_link_libraries(scoria PRIVATE kernel32 OneCore psapi ws2_32 user32)
        endif()
        if(TARGET scoria_shaders)
            add_dependencies(scoria scoria_shaders)
        endif()
    endif()
endif()

# Phase 5: On-the-fly backbone hybrid-Q4 requantizer tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/requant_backbone.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_requant.c")
    add_executable(test_requant
        src/gguf_index.c
        src/quant_cpu.c
        src/requant_backbone.c
        tests/test_requant.c
    )
    target_include_directories(test_requant PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_requant PRIVATE kernel32)
    endif()
endif()

# Phase 5-6: MTP + Prompt-Lookup speculative decoding tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/mtp_spec.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mtp_verify.c")
    add_executable(test_mtp_verify
        src/gguf_index.c
        src/quant_cpu.c
        src/cpu_ref.c
        src/sam_lookup.c
        src/mtp_spec.c
        tests/test_mtp_verify.c
    )
    target_include_directories(test_mtp_verify PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_mtp_verify PRIVATE kernel32)
    endif()
endif()

# Phase 6: Bare-metal WinSock2 OpenAI HTTP/SSE server tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/http_server.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_http_server.c")
    add_executable(test_http_server
        src/http_server.c
        tests/test_http_server.c
    )
    target_include_directories(test_http_server PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_http_server PRIVATE kernel32 ws2_32)
    endif()
endif()

# Phase 2 LL9: Standalone lossless contiguous dual-NVMe expert packer
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/scoria_pack.c")
    add_executable(scoria_pack
        src/gguf_index.c
        tools/scoria_pack.c
    )
    target_include_directories(scoria_pack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(scoria_pack PRIVATE kernel32)
    endif()
endif()

# Phase 4 P4-5a: HOBBIT 2-bit (Q2_K) offline shadow expert packer & tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/scoria_pack_hobbit.c")
    add_executable(scoria_pack_hobbit
        src/gguf_index.c
        src/quant_cpu.c
        src/requant_backbone.c
        tools/scoria_pack_hobbit.c
    )
    target_include_directories(scoria_pack_hobbit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(scoria_pack_hobbit PRIVATE kernel32)
    endif()
endif()

# Phase 6 P6-4: KBVQ-MoE 2.25-bpw codebook VQ offline shadow expert packer
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/scoria_pack_kbvq.c")
    add_executable(scoria_pack_kbvq
        src/gguf_index.c
        src/quant_cpu.c
        src/requant_backbone.c
        tools/scoria_pack_kbvq.c
    )
    target_include_directories(scoria_pack_kbvq PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(scoria_pack_kbvq PRIVATE kernel32)
    endif()
endif()

# Phase 7 P7-5a: Q3_S 3.50-bpw offline shadow expert packer
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/scoria_pack_q3s.c")
    add_executable(scoria_pack_q3s
        src/gguf_index.c
        src/quant_cpu.c
        src/requant_backbone.c
        tools/scoria_pack_q3s.c
    )
    target_include_directories(scoria_pack_q3s PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(scoria_pack_q3s PRIVATE kernel32)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hobbit_q2.c")
    if(DEFINED SCORIA_VK_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_core.c")
        add_executable(test_hobbit_q2
            src/gguf_index.c
            src/quant_cpu.c
            src/requant_backbone.c
            src/vk_core.c
            tests/test_hobbit_q2.c
        )
        target_include_directories(test_hobbit_q2 PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        target_compile_definitions(test_hobbit_q2 PRIVATE SCORIA_HAS_VK=1)
        target_link_libraries(test_hobbit_q2 PRIVATE "${SCORIA_VK_LIB}")
        if(TARGET scoria_shaders)
            add_dependencies(test_hobbit_q2 scoria_shaders)
        endif()
    else()
        add_executable(test_hobbit_q2
            src/gguf_index.c
            src/quant_cpu.c
            src/requant_backbone.c
            tests/test_hobbit_q2.c
        )
        target_include_directories(test_hobbit_q2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endif()
    if(WIN32)
        target_link_libraries(test_hobbit_q2 PRIVATE kernel32)
    endif()
endif()

# Phase 4 P4-6b: REAP offline expert pruner tool
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/scoria_reap_prune.c")
    add_executable(scoria_reap_prune
        src/gguf_index.c
        src/reap_calib.c
        tools/scoria_reap_prune.c
    )
    target_include_directories(scoria_reap_prune PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(scoria_reap_prune PRIVATE kernel32)
    endif()
endif()

# Phase 4 P4-6a/b: REAP offline expert calibrator & pruner tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reap_calib.c")
    if(DEFINED SCORIA_VK_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_core.c")
        add_executable(test_reap_calib
            src/gguf_index.c
            src/reap_calib.c
            src/vk_core.c
            tests/test_reap_calib.c
        )
        target_include_directories(test_reap_calib PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${SCORIA_VK_INCLUDE}"
        )
        target_compile_definitions(test_reap_calib PRIVATE SCORIA_HAS_VK=1)
        target_link_libraries(test_reap_calib PRIVATE "${SCORIA_VK_LIB}")
        if(TARGET scoria_shaders)
            add_dependencies(test_reap_calib scoria_shaders)
        endif()
    else()
        add_executable(test_reap_calib
            src/gguf_index.c
            src/reap_calib.c
            tests/test_reap_calib.c
        )
        target_include_directories(test_reap_calib PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endif()
    if(WIN32)
        target_link_libraries(test_reap_calib PRIVATE kernel32)
    endif()
    if(TARGET scoria_reap_prune)
        add_dependencies(test_reap_calib scoria_reap_prune)
    endif()
endif()

# DFlash2 DF-1: Zero-mmap .scdf2 loader & pack parity tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/dflash2_loader.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dflash2_pack.c")
    add_executable(test_dflash2_pack
        src/quant_cpu.c
        src/dflash2_loader.c
        tests/test_dflash2_pack.c
    )
    target_include_directories(test_dflash2_pack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(WIN32)
        target_link_libraries(test_dflash2_pack PRIVATE kernel32)
    else()
        target_link_libraries(test_dflash2_pack PRIVATE m)
    endif()
endif()

# DFlash2 DF-2: Vulkan DFlash2 forward engine & Host CandidateSelector parity test
if(DEFINED SCORIA_VK_LIB
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/dflash2_vk.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dflash2_gpu.c")
    add_executable(test_dflash2_gpu
        src/quant_cpu.c
        src/dflash2_loader.c
        src/vk_core.c
        src/dflash2_vk.c
        tests/test_dflash2_gpu.c
    )
    target_include_directories(test_dflash2_gpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${SCORIA_VK_INCLUDE}"
    )
    target_link_libraries(test_dflash2_gpu PRIVATE "${SCORIA_VK_LIB}")
    if(WIN32)
        target_link_libraries(test_dflash2_gpu PRIVATE kernel32)
    else()
        target_link_libraries(test_dflash2_gpu PRIVATE m)
    endif()
    if(TARGET scoria_shaders)
        add_dependencies(test_dflash2_gpu scoria_shaders)
    endif()
endif()

# Track 3b: Qwen4-Lookahead 4-stream HC router GPU parity & circuit breaker test
if(DEFINED SCORIA_VK_LIB
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_q4la_gpu.c")
    add_executable(test_q4la_gpu
        src/vk_core.c
        tests/test_q4la_gpu.c
    )
    target_include_directories(test_q4la_gpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${SCORIA_VK_INCLUDE}"
    )
    target_link_libraries(test_q4la_gpu PRIVATE "${SCORIA_VK_LIB}")
    if(WIN32)
        target_link_libraries(test_q4la_gpu PRIVATE kernel32)
    else()
        target_link_libraries(test_q4la_gpu PRIVATE m)
    endif()
    if(TARGET scoria_shaders)
        add_dependencies(test_q4la_gpu scoria_shaders)
    endif()
endif()

# Track 4: DSpine2-b8 Vulkan forward engine parity test
if(DEFINED SCORIA_VK_LIB
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/dspine2_vk.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dspine2_gpu.c")
    add_executable(test_dspine2_gpu
        src/gguf_index.c
        src/quant_cpu.c
        src/dspine2_loader.c
        src/vk_core.c
        src/dspine2_vk.c
        tests/test_dspine2_gpu.c
    )
    target_include_directories(test_dspine2_gpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${SCORIA_VK_INCLUDE}"
    )
    target_link_libraries(test_dspine2_gpu PRIVATE "${SCORIA_VK_LIB}")
    if(WIN32)
        target_link_libraries(test_dspine2_gpu PRIVATE kernel32)
    else()
        target_link_libraries(test_dspine2_gpu PRIVATE m)
    endif()
    if(TARGET scoria_shaders)
        add_dependencies(test_dspine2_gpu scoria_shaders)
    endif()
endif()

# Track 6: SamLookup burst speculative editing unit test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/sam_lookup.c"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sam_lookup.c")
    add_executable(test_sam_lookup
        src/sam_lookup.c
        tests/test_sam_lookup.c
    )
    target_include_directories(test_sam_lookup PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()

# CE-5: Pure-Vulkan EXL3 trellis + writer overlay parity tests
if(DEFINED SCORIA_VK_LIB
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_exl3_vk.c")
    add_executable(test_exl3_vk
        src/vk_core.c
        tests/test_exl3_vk.c
    )
    target_include_directories(test_exl3_vk PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${SCORIA_VK_INCLUDE}"
    )
    target_link_libraries(test_exl3_vk PRIVATE "${SCORIA_VK_LIB}")
    if(WIN32)
        target_link_libraries(test_exl3_vk PRIVATE kernel32)
    else()
        target_link_libraries(test_exl3_vk PRIVATE m)
    endif()
    if(TARGET scoria_shaders)
        add_dependencies(test_exl3_vk scoria_shaders)
    endif()
endif()
