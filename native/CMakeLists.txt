cmake_minimum_required(VERSION 3.22)
project(quirky_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Locate JNI headers from JDK 25+ (or JAVA_HOME)
if(NOT DEFINED ENV{JAVA_HOME})
    foreach(_jdk IN ITEMS
        "/usr/lib/jvm/java-25-openjdk"
        "/usr/lib/jvm/java-25-openjdk-amd64"
        "/usr/lib/jvm/default-java"
        "/usr/lib/jvm/default"
    )
        if(EXISTS "${_jdk}/include/jni.h")
            set(ENV{JAVA_HOME} "${_jdk}")
            break()
        endif()
    endforeach()
endif()
find_package(JNI REQUIRED)

if(WIN32)
    set(_TORCH_MARKER "lib/torch.dll")
else()
    set(_TORCH_MARKER "lib/libtorch.so")
endif()

# Auto-locate LibTorch:
# 1. Explicit QUIRKY_TORCH_DIR / LIBTORCH_HOME / LIBTORCH env or CMake variable
# 2. Active Python's `torch` installation (via python3 / python)
# 3. Common Conda / venv / system LibTorch paths under $HOME, /opt, /usr/local
if(DEFINED QUIRKY_TORCH_DIR AND NOT "${QUIRKY_TORCH_DIR}" STREQUAL "")
    set(TORCH_ROOT "${QUIRKY_TORCH_DIR}")
elseif(DEFINED ENV{QUIRKY_TORCH_DIR} AND NOT "$ENV{QUIRKY_TORCH_DIR}" STREQUAL "")
    set(TORCH_ROOT "$ENV{QUIRKY_TORCH_DIR}")
elseif(DEFINED ENV{LIBTORCH_HOME} AND NOT "$ENV{LIBTORCH_HOME}" STREQUAL "")
    set(TORCH_ROOT "$ENV{LIBTORCH_HOME}")
elseif(DEFINED ENV{LIBTORCH} AND NOT "$ENV{LIBTORCH}" STREQUAL "")
    set(TORCH_ROOT "$ENV{LIBTORCH}")
else()
    set(TORCH_ROOT "")
    find_program(_QUIRKY_PYTHON NAMES python3 python)
    if(_QUIRKY_PYTHON)
        execute_process(
            COMMAND "${_QUIRKY_PYTHON}" -c "import os, torch; print(os.path.dirname(torch.__file__))"
            OUTPUT_VARIABLE _PY_TORCH_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _PY_TORCH_RC
        )
        if(_PY_TORCH_RC EQUAL 0 AND EXISTS "${_PY_TORCH_DIR}/${_TORCH_MARKER}")
            set(TORCH_ROOT "${_PY_TORCH_DIR}")
        endif()
    endif()
    if("${TORCH_ROOT}" STREQUAL "")
        set(_TORCH_GLOBS
            "$ENV{QUIRKY_ROOT_DIR}/runtime/libtorch"
            "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/libtorch"
            "$ENV{CONDA_PREFIX}/lib/python*/site-packages/torch"
            "$ENV{CONDA_PREFIX}/Lib/site-packages/torch"
            "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/torch"
            "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/torch"
            "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/torch"
            "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/torch"
            "$ENV{HOME}/ComfyUI/venv/lib/python*/site-packages/torch"
            "$ENV{HOME}/.venv/lib/python*/site-packages/torch"
            "$ENV{HOME}/libtorch"
            "/opt/libtorch"
            "/usr/local/libtorch"
        )
        foreach(_pattern IN LISTS _TORCH_GLOBS)
            file(GLOB _matches "${_pattern}")
            foreach(_cand IN LISTS _matches)
                if(EXISTS "${_cand}/${_TORCH_MARKER}" AND EXISTS "${_cand}/include/torch/csrc/api/include")
                    set(TORCH_ROOT "${_cand}")
                    break()
                endif()
            endforeach()
            if(NOT "${TORCH_ROOT}" STREQUAL "")
                break()
            endif()
        endforeach()
    endif()
endif()

if("${TORCH_ROOT}" STREQUAL "" OR NOT EXISTS "${TORCH_ROOT}/${_TORCH_MARKER}")
    message(FATAL_ERROR
        "Could not locate LibTorch (${_TORCH_MARKER} + headers).\n"
        "Set QUIRKY_TORCH_DIR (or LIBTORCH_HOME) to your LibTorch or PyTorch package directory, e.g.:\n"
        "  export QUIRKY_TORCH_DIR=/path/to/libtorch\n"
        "  export QUIRKY_TORCH_DIR=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
    )
endif()
message(STATUS "QuirkyUI using LibTorch at: ${TORCH_ROOT}")

set(TORCH_INCLUDE_DIRS
    "${TORCH_ROOT}/include"
    "${TORCH_ROOT}/include/torch/csrc/api/include"
)
set(TORCH_LIB_DIR "${TORCH_ROOT}/lib")

find_library(TORCH_LIB torch PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_CPU_LIB torch_cpu PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(C10_LIB c10 PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_CUDA_LIB torch_cuda PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH)
find_library(C10_CUDA_LIB c10_cuda PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH)
find_package(CUDAToolkit QUIET)

# Enable native CUDA compilation for fused INT8 ConvRot / GEMV / epilogue kernels when nvcc is available
set(QUIRKY_CUDA_SOURCES "")
set(QUIRKY_HAS_CUDA_KERNELS FALSE)
if(TORCH_CUDA_LIB AND CUDAToolkit_FOUND)
    find_program(QUIRKY_NVCC nvcc HINTS "${CUDAToolkit_BIN_DIR}" /opt/cuda/bin)
    if(QUIRKY_NVCC)
        # Prefer g++-14 if available (GCC 16 is newer than nvcc's default host compiler check)
        if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
            find_program(QUIRKY_GCC14 g++-14)
            if(QUIRKY_GCC14)
                set(CMAKE_CUDA_HOST_COMPILER "${QUIRKY_GCC14}" CACHE FILEPATH "" FORCE)
            endif()
        endif()
        option(QUIRKY_PORTABLE_CUDA "Build multi-architecture CUDA fatbin for release distribution (SM 75..120)" OFF)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            if(QUIRKY_PORTABLE_CUDA)
                if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
                    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120-virtual" CACHE STRING "" FORCE)
                else()
                    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90-virtual" CACHE STRING "" FORCE)
                endif()
            else()
                set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "" FORCE)
            endif()
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
        set(QUIRKY_CUDA_SOURCES src/quirky_int8_cuda.cu src/quirky_gguf_cuda.cu)
        set(QUIRKY_HAS_CUDA_KERNELS TRUE)
    endif()
endif()

add_library(quirky_native SHARED
    src/quirky_torch.cpp
    src/quirky_aimdo.cpp
    ${QUIRKY_CUDA_SOURCES}
)

target_include_directories(quirky_native PRIVATE
    ${JNI_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    $<$<BOOL:${CUDAToolkit_FOUND}>:${CUDAToolkit_INCLUDE_DIRS}>
)

target_compile_definitions(quirky_native PRIVATE
    _GLIBCXX_USE_CXX11_ABI=1
    $<$<AND:$<BOOL:${TORCH_CUDA_LIB}>,$<BOOL:${CUDAToolkit_FOUND}>>:QUIRKY_HAS_CUDA=1>
    $<$<BOOL:${QUIRKY_HAS_CUDA_KERNELS}>:QUIRKY_HAS_CUDA_KERNELS=1>
)

if(MSVC)
    target_compile_options(quirky_native PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /bigobj /wd4244 /wd4267 /wd4996>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -allow-unsupported-compiler>
    )
    target_link_libraries(quirky_native PRIVATE
        ${TORCH_LIB}
        ${TORCH_CPU_LIB}
        ${C10_LIB}
    )
    if(TORCH_CUDA_LIB AND CUDAToolkit_FOUND)
        target_link_libraries(quirky_native PRIVATE
            ${TORCH_CUDA_LIB}
            ${C10_CUDA_LIB}
            CUDA::cudart_static
        )
        target_link_options(quirky_native PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
        set_target_properties(quirky_native PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()
    set_target_properties(quirky_native PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}"
    )
else()
    target_compile_options(quirky_native PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-deprecated-declarations -Wno-ignored-attributes>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -allow-unsupported-compiler>
    )
    target_link_libraries(quirky_native PRIVATE
        ${TORCH_LIB}
        ${TORCH_CPU_LIB}
        ${C10_LIB}
        dl
        pthread
    )
    if(TORCH_CUDA_LIB AND CUDAToolkit_FOUND)
        target_link_libraries(quirky_native PRIVATE
            -Wl,--no-as-needed
            ${TORCH_CUDA_LIB}
            ${C10_CUDA_LIB}
            -Wl,--as-needed
            CUDA::cudart_static
        )
        set_target_properties(quirky_native PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()
    set_target_properties(quirky_native PROPERTIES
        BUILD_RPATH "${TORCH_LIB_DIR}"
        INSTALL_RPATH "${TORCH_LIB_DIR}"
    )
endif()
