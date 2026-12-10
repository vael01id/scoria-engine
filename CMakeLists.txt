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
    add_compile_options(-O2 -mavx2 -Wall -Wextra)
endif()

add_executable(test_gguf_audit
    src/gguf_index.c
    tests/test_gguf_audit.c
)
target_include_directories(test_gguf_audit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
if(WIN32)
    target_link_libraries(test_gguf_audit PRIVATE kernel32)
endif()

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
