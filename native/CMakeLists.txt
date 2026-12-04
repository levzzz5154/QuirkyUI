cmake_minimum_required(VERSION 3.22)
project(quirky_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Locate JNI headers from JDK 21 (or JAVA_HOME)
if(NOT DEFINED ENV{JAVA_HOME})
    set(ENV{JAVA_HOME} "/usr/lib/jvm/java-21-openjdk")
endif()
find_package(JNI REQUIRED)

# Locate local LibTorch (default: local ComfyUI conda env)
if(DEFINED ENV{QUIRKY_TORCH_DIR})
    set(TORCH_ROOT "$ENV{QUIRKY_TORCH_DIR}")
else()
    set(TORCH_ROOT "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/torch")
endif()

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
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "" FORCE)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(QUIRKY_CUDA_SOURCES src/quirky_int8_cuda.cu)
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
        CUDA::cudart
        -Wl,--as-needed
    )
endif()

set_target_properties(quirky_native PROPERTIES
    BUILD_RPATH "${TORCH_LIB_DIR}"
    INSTALL_RPATH "${TORCH_LIB_DIR}"
)
