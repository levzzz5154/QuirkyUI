#include <jni.h>
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Parallel.h>
#include <ATen/ops/rms_norm.h>
#include <c10/core/GradMode.h>

#ifdef QUIRKY_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif

#ifdef QUIRKY_HAS_CUDA_KERNELS
#include "quirky_int8_cuda.h"
#include "quirky_gguf_cuda.h"
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void throwJava(JNIEnv* env, const char* msg) {
    if (env->ExceptionCheck()) return;
    jclass exClass = env->FindClass("ai/quirkyui/torch/TorchException");
    if (!exClass) {
        exClass = env->FindClass("java/lang/RuntimeException");
    }
    if (exClass) {
        env->ThrowNew(exClass, msg ? msg : "Unknown native LibTorch error");
    }
}

#define QUIRKY_TRY try { c10::NoGradGuard _quirky_no_grad;
#define QUIRKY_CATCH(ret) } catch (const std::exception& e) { throwJava(env, e.what()); return ret; } catch (...) { throwJava(env, "Unknown C++ exception in LibTorch"); return ret; }
#define QUIRKY_CATCH_VOID } catch (const std::exception& e) { throwJava(env, e.what()); } catch (...) { throwJava(env, "Unknown C++ exception in LibTorch"); }

inline jlong boxTensor(at::Tensor t) {
    return reinterpret_cast<jlong>(new at::Tensor(std::move(t)));
}

inline at::Tensor& unboxTensor(jlong handle) {
    if (handle == 0) {
        throw std::runtime_error("Attempted to use a closed or null Tensor handle");
    }
    return *reinterpret_cast<at::Tensor*>(handle);
}

// DType codes matching Kotlin DType enum ordinals:
// 0=FLOAT32, 1=FLOAT16, 2=BFLOAT16, 3=FLOAT64, 4=INT8, 5=UINT8, 6=INT16, 7=INT32, 8=INT64, 9=BOOL, 10=FLOAT8_E4M3FN, 11=FLOAT8_E5M2
inline c10::ScalarType toScalarType(jint code) {
    switch (code) {
        case 0: return at::kFloat;
        case 1: return at::kHalf;
        case 2: return at::kBFloat16;
        case 3: return at::kDouble;
        case 4: return at::kChar;
        case 5: return at::kByte;
        case 6: return at::kShort;
        case 7: return at::kInt;
        case 8: return at::kLong;
        case 9: return at::kBool;
        case 10: return at::kFloat8_e4m3fn;
        case 11: return at::kFloat8_e5m2;
        default: throw std::runtime_error("Unsupported DType code: " + std::to_string(code));
    }
}

inline jint fromScalarType(c10::ScalarType st) {
    switch (st) {
        case at::kFloat: return 0;
        case at::kHalf: return 1;
        case at::kBFloat16: return 2;
        case at::kDouble: return 3;
        case at::kChar: return 4;
        case at::kByte: return 5;
        case at::kShort: return 6;
        case at::kInt: return 7;
        case at::kLong: return 8;
        case at::kBool: return 9;
        case at::kFloat8_e4m3fn: return 10;
        case at::kFloat8_e5m2: return 11;
        default: return 0;
    }
}

// Device type codes: 0=CPU, 1=CUDA
inline c10::Device toDevice(jint devType, jint devIdx) {
    if (devType == 1) {
        return c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(devIdx));
    }
    return c10::Device(c10::DeviceType::CPU);
}

inline std::vector<int64_t> toLongVec(JNIEnv* env, jlongArray arr) {
    if (!arr) return {};
    jsize len = env->GetArrayLength(arr);
    std::vector<int64_t> out(len);
    if (len > 0) {
        env->GetLongArrayRegion(arr, 0, len, reinterpret_cast<jlong*>(out.data()));
    }
    return out;
}

inline std::string toStdString(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

// Keep mmap backing alive as long as any zero-copy CPU tensor references it
struct MmapRegion {
#ifdef _WIN32
    void* addr = nullptr;
    size_t size = 0;
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;

    ~MmapRegion() {
        if (addr != nullptr) {
            UnmapViewOfFile(addr);
        }
        if (hMap != nullptr) {
            CloseHandle(hMap);
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
        }
    }
#else
    void* addr = MAP_FAILED;
    size_t size = 0;
    int fd = -1;

    ~MmapRegion() {
        if (addr != MAP_FAILED && size > 0) {
            munmap(addr, size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
#endif
};

} // namespace

extern "C" {

// ===================== Runtime & CUDA =====================

JNIEXPORT jboolean JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaIsAvailable(JNIEnv* env, jclass) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    return at::hasCUDA() && at::cuda::is_available() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
    QUIRKY_CATCH(JNI_FALSE)
}

JNIEXPORT jint JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaDeviceCount(JNIEnv* env, jclass) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    return static_cast<jint>(c10::cuda::device_count());
#else
    return 0;
#endif
    QUIRKY_CATCH(0)
}

JNIEXPORT jstring JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaDeviceName(JNIEnv* env, jclass, jint deviceIdx) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, deviceIdx);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err));
    }
    return env->NewStringUTF(prop.name);
#else
    return env->NewStringUTF("CPU");
#endif
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaMemoryInfo(JNIEnv* env, jclass, jint deviceIdx) {
    QUIRKY_TRY
    jlong info[4] = {0, 0, 0, 0}; // free, total, torch_allocated, torch_reserved
#ifdef QUIRKY_HAS_CUDA
    int prevDev = 0;
    cudaGetDevice(&prevDev);
    cudaSetDevice(deviceIdx);
    size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess) {
        info[0] = static_cast<jlong>(freeMem);
        info[1] = static_cast<jlong>(totalMem);
    }
    try {
        auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(deviceIdx);
        info[2] = static_cast<jlong>(stats.allocated_bytes[0].current);
        info[3] = static_cast<jlong>(stats.reserved_bytes[0].current);
    } catch (...) {
        // Allocator not yet lazily initialized; allocated/reserved remain 0
    }
    cudaSetDevice(prevDev);
#endif
    jlongArray out = env->NewLongArray(4);
    env->SetLongArrayRegion(out, 0, 4, info);
    return out;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaEmptyCache(JNIEnv* env, jclass) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (at::cuda::is_available()) {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
#endif
    QUIRKY_CATCH_VOID
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaSynchronize(JNIEnv* env, jclass, jint deviceIdx) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (at::cuda::is_available()) {
        int prevDev = 0;
        cudaGetDevice(&prevDev);
        cudaSetDevice(deviceIdx);
        cudaDeviceSynchronize();
        cudaSetDevice(prevDev);
    }
#endif
    QUIRKY_CATCH_VOID
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_setNumThreads(JNIEnv* env, jclass, jint threads) {
    QUIRKY_TRY
    at::set_num_threads(threads);
    QUIRKY_CATCH_VOID
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_trimCpuMemory(JNIEnv*, jclass) {
#if defined(__linux__) && defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// ===================== Lifecycle =====================

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_deleteTensor(JNIEnv*, jclass, jlong handle) {
    if (handle != 0) {
        delete reinterpret_cast<at::Tensor*>(handle);
    }
}

// ===================== Creation =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_zeros(
    JNIEnv* env, jclass, jlongArray shapeArr, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(toDevice(devType, devIdx));
    return boxTensor(at::zeros(shape, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_ones(
    JNIEnv* env, jclass, jlongArray shapeArr, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(toDevice(devType, devIdx));
    return boxTensor(at::ones(shape, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_full(
    JNIEnv* env, jclass, jlongArray shapeArr, jdouble fillVal, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(toDevice(devType, devIdx));
    return boxTensor(at::full(shape, fillVal, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_arange(
    JNIEnv* env, jclass, jdouble start, jdouble end, jdouble step, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(toDevice(devType, devIdx));
    return boxTensor(at::arange(start, end, step, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_linspace(
    JNIEnv* env, jclass, jdouble start, jdouble end, jlong steps, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(toDevice(devType, devIdx));
    return boxTensor(at::linspace(start, end, steps, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_randn(
    JNIEnv* env, jclass, jlongArray shapeArr, jlong seed, jboolean hasSeed, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    auto dev = toDevice(devType, devIdx);
    auto opts = at::TensorOptions().dtype(toScalarType(dtypeCode)).device(dev);
    if (hasSeed == JNI_TRUE) {
        at::Generator gen;
        if (dev.is_cuda()) {
#ifdef QUIRKY_HAS_CUDA
            gen = at::cuda::detail::createCUDAGenerator(dev.index());
#else
            gen = at::detail::createCPUGenerator();
#endif
        } else {
            gen = at::detail::createCPUGenerator();
        }
        gen.set_current_seed(static_cast<uint64_t>(seed));
        return boxTensor(at::randn(shape, gen, opts));
    }
    return boxTensor(at::randn(shape, opts));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fromFloatArray(
    JNIEnv* env, jclass, jfloatArray data, jlongArray shapeArr
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    jsize len = env->GetArrayLength(data);
    at::Tensor t = at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    if (t.numel() != len) {
        throw std::runtime_error("Float array length does not match shape numel");
    }
    if (len > 0) {
        env->GetFloatArrayRegion(data, 0, len, t.data_ptr<float>());
    }
    return boxTensor(std::move(t));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fromIntArray(
    JNIEnv* env, jclass, jintArray data, jlongArray shapeArr
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    jsize len = env->GetArrayLength(data);
    at::Tensor t = at::empty(shape, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
    if (t.numel() != len) {
        throw std::runtime_error("Int array length does not match shape numel");
    }
    if (len > 0) {
        env->GetIntArrayRegion(data, 0, len, reinterpret_cast<jint*>(t.data_ptr<int32_t>()));
    }
    return boxTensor(std::move(t));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fromLongArray(
    JNIEnv* env, jclass, jlongArray data, jlongArray shapeArr
) {
    QUIRKY_TRY
    auto shape = toLongVec(env, shapeArr);
    jsize len = env->GetArrayLength(data);
    at::Tensor t = at::empty(shape, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    if (t.numel() != len) {
        throw std::runtime_error("Long array length does not match shape numel");
    }
    if (len > 0) {
        env->GetLongArrayRegion(data, 0, len, reinterpret_cast<jlong*>(t.data_ptr<int64_t>()));
    }
    return boxTensor(std::move(t));
    QUIRKY_CATCH(0)
}

// Fast mmap slice loader for safetensors: opens file once or reuses mmap handle!
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_mmapOpen(JNIEnv* env, jclass, jstring pathStr) {
    QUIRKY_TRY
    std::string path = toStdString(env, pathStr);
#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open file for mmap: " + path);
    }
    LARGE_INTEGER fileSize{};
    if (!GetFileSizeEx(hFile, &fileSize) || fileSize.QuadPart <= 0) {
        CloseHandle(hFile);
        throw std::runtime_error("GetFileSizeEx failed for: " + path);
    }
    size_t sz = static_cast<size_t>(fileSize.QuadPart);
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMappingA failed for: " + path);
    }
    void* addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!addr) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile failed for: " + path);
    }
    auto* holder = new std::shared_ptr<MmapRegion>(std::make_shared<MmapRegion>());
    (*holder)->addr = addr;
    (*holder)->size = sz;
    (*holder)->hFile = hFile;
    (*holder)->hMap = hMap;
    return reinterpret_cast<jlong>(holder);
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open file for mmap: " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat failed for: " + path);
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed for: " + path);
    }
    // Let Linux page-fault slices on demand rather than eagerly pulling skipped tensors (e.g. Qwen3.5 vision/MTP) into RAM.
    auto* holder = new std::shared_ptr<MmapRegion>(std::make_shared<MmapRegion>());
    (*holder)->addr = addr;
    (*holder)->size = sz;
    (*holder)->fd = fd;
    return reinterpret_cast<jlong>(holder);
#endif
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_mmapRetain(JNIEnv* env, jclass, jlong mmapHandle) {
    QUIRKY_TRY
    if (mmapHandle == 0) return 0;
    auto& orig = *reinterpret_cast<std::shared_ptr<MmapRegion>*>(mmapHandle);
    return reinterpret_cast<jlong>(new std::shared_ptr<MmapRegion>(orig));
    QUIRKY_CATCH(0)
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_mmapClose(JNIEnv*, jclass, jlong mmapHandle) {
    if (mmapHandle != 0) {
        delete reinterpret_cast<std::shared_ptr<MmapRegion>*>(mmapHandle);
    }
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_tensorFromMmapSlice(
    JNIEnv* env, jclass,
    jlong mmapHandle, jlong byteOffset, jlong byteLength,
    jlongArray shapeArr, jint dtypeCode,
    jint targetDtypeCode, jint targetDevType, jint targetDevIdx, jboolean copyZeroCopyCpu
) {
    QUIRKY_TRY
    if (mmapHandle == 0) {
        throw std::runtime_error("Null mmapHandle");
    }
    auto region = *reinterpret_cast<std::shared_ptr<MmapRegion>*>(mmapHandle);
    if (byteOffset < 0 || byteLength < 0 || static_cast<size_t>(byteOffset + byteLength) > region->size) {
        throw std::runtime_error("mmap slice out of bounds");
    }
    auto shape = toLongVec(env, shapeArr);
    auto srcDtype = toScalarType(dtypeCode);
    auto dstDtype = targetDtypeCode >= 0 ? toScalarType(targetDtypeCode) : srcDtype;
    auto dstDev = toDevice(targetDevType, targetDevIdx);

    void* ptr = static_cast<uint8_t*>(region->addr) + byteOffset;
    // Keep region alive via deleter capturing shared_ptr
    auto* regionRef = new std::shared_ptr<MmapRegion>(region);
    at::Tensor cpuView = at::from_blob(
        ptr,
        shape,
        [regionRef](void*) { delete regionRef; },
        at::TensorOptions().dtype(srcDtype).device(at::kCPU)
    );

    if (dstDev.is_cpu() && dstDtype == srcDtype && copyZeroCopyCpu == JNI_FALSE) {
        return boxTensor(std::move(cpuView));
    }
    at::Tensor out = cpuView.to(at::TensorOptions().device(dstDev).dtype(dstDtype), /*non_blocking=*/false, /*copy=*/true);
    return boxTensor(std::move(out));
    QUIRKY_CATCH(0)
}

// ===================== Metadata & Data Extraction =====================

JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_shape(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    const auto& t = unboxTensor(h);
    auto sizes = t.sizes();
    jlongArray out = env->NewLongArray(static_cast<jsize>(sizes.size()));
    if (!sizes.empty()) {
        std::vector<jlong> buf(sizes.begin(), sizes.end());
        env->SetLongArrayRegion(out, 0, static_cast<jsize>(buf.size()), buf.data());
    }
    return out;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jint JNICALL Java_ai_quirkyui_torch_NativeTorch_dtype(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return fromScalarType(unboxTensor(h).scalar_type());
    QUIRKY_CATCH(0)
}

JNIEXPORT jint JNICALL Java_ai_quirkyui_torch_NativeTorch_deviceType(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return unboxTensor(h).is_cuda() ? 1 : 0;
    QUIRKY_CATCH(0)
}

JNIEXPORT jint JNICALL Java_ai_quirkyui_torch_NativeTorch_deviceIndex(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    const auto& t = unboxTensor(h);
    return t.is_cuda() ? static_cast<jint>(t.get_device()) : 0;
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_numel(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return static_cast<jlong>(unboxTensor(h).numel());
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_nbytes(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    const auto& t = unboxTensor(h);
    return static_cast<jlong>(t.numel() * t.element_size());
    QUIRKY_CATCH(0)
}

JNIEXPORT jfloatArray JNICALL Java_ai_quirkyui_torch_NativeTorch_toFloatArray(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    at::Tensor cpu = unboxTensor(h).to(at::kCPU, at::kFloat).contiguous();
    jsize n = static_cast<jsize>(cpu.numel());
    jfloatArray out = env->NewFloatArray(n);
    if (n > 0) {
        env->SetFloatArrayRegion(out, 0, n, cpu.data_ptr<float>());
    }
    return out;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jbyteArray JNICALL Java_ai_quirkyui_torch_NativeTorch_toByteArray(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    at::Tensor cpu = unboxTensor(h).to(at::kCPU, at::kByte).contiguous();
    jsize n = static_cast<jsize>(cpu.numel());
    jbyteArray out = env->NewByteArray(n);
    if (n > 0) {
        env->SetByteArrayRegion(out, 0, n, reinterpret_cast<const jbyte*>(cpu.data_ptr<uint8_t>()));
    }
    return out;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_toLongArray(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    at::Tensor cpu = unboxTensor(h).to(at::kCPU, at::kLong).contiguous();
    jsize n = static_cast<jsize>(cpu.numel());
    jlongArray out = env->NewLongArray(n);
    if (n > 0) {
        env->SetLongArrayRegion(out, 0, n, reinterpret_cast<const jlong*>(cpu.data_ptr<int64_t>()));
    }
    return out;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jdouble JNICALL Java_ai_quirkyui_torch_NativeTorch_itemDouble(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return unboxTensor(h).item<double>();
    QUIRKY_CATCH(0.0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_itemLong(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return static_cast<jlong>(unboxTensor(h).item<int64_t>());
    QUIRKY_CATCH(0)
}

// ===================== Conversion & Clone =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_to(
    JNIEnv* env, jclass, jlong h, jint dtypeCode, jint devType, jint devIdx
) {
    QUIRKY_TRY
    const auto& t = unboxTensor(h);
    auto st = dtypeCode >= 0 ? toScalarType(dtypeCode) : t.scalar_type();
    auto dev = devType >= 0 ? toDevice(devType, devIdx) : t.device();
    return boxTensor(t.to(at::TensorOptions().dtype(st).device(dev)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_clone(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).clone());
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_contiguous(JNIEnv* env, jclass, jlong h) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).contiguous());
    QUIRKY_CATCH(0)
}

// ===================== Shape & Indexing =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_reshape(JNIEnv* env, jclass, jlong h, jlongArray shapeArr) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).reshape(toLongVec(env, shapeArr)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_permute(JNIEnv* env, jclass, jlong h, jlongArray dimsArr) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).permute(toLongVec(env, dimsArr)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_transpose(JNIEnv* env, jclass, jlong h, jlong dim0, jlong dim1) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).transpose(dim0, dim1));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_unsqueeze(JNIEnv* env, jclass, jlong h, jlong dim) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).unsqueeze(dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_squeeze(JNIEnv* env, jclass, jlong h, jlong dim) {
    QUIRKY_TRY
    if (dim == -999) {
        return boxTensor(unboxTensor(h).squeeze());
    }
    return boxTensor(unboxTensor(h).squeeze(dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_expand(JNIEnv* env, jclass, jlong h, jlongArray shapeArr) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).expand(toLongVec(env, shapeArr)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_repeat(JNIEnv* env, jclass, jlong h, jlongArray repeatsArr) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).repeat(toLongVec(env, repeatsArr)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_repeatInterleave(
    JNIEnv* env, jclass, jlong h, jlong repeats, jlong dim
) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).repeat_interleave(repeats, dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_slice(
    JNIEnv* env, jclass, jlong h, jlong dim, jlong start, jlong end, jlong step
) {
    QUIRKY_TRY
    std::optional<int64_t> optStart = (start == INT64_MIN) ? std::nullopt : std::optional<int64_t>(start);
    std::optional<int64_t> optEnd = (end == INT64_MAX) ? std::nullopt : std::optional<int64_t>(end);
    return boxTensor(unboxTensor(h).slice(dim, optStart, optEnd, step));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_select(JNIEnv* env, jclass, jlong h, jlong dim, jlong index) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).select(dim, index));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_indexSelect(
    JNIEnv* env, jclass, jlong h, jlong dim, jlong indexHandle
) {
    QUIRKY_TRY
    return boxTensor(unboxTensor(h).index_select(dim, unboxTensor(indexHandle)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_cat(JNIEnv* env, jclass, jlongArray handlesArr, jlong dim) {
    QUIRKY_TRY
    auto handles = toLongVec(env, handlesArr);
    std::vector<at::Tensor> tensors;
    tensors.reserve(handles.size());
    for (auto h : handles) {
        tensors.push_back(unboxTensor(h));
    }
    return boxTensor(at::cat(tensors, dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_stack(JNIEnv* env, jclass, jlongArray handlesArr, jlong dim) {
    QUIRKY_TRY
    auto handles = toLongVec(env, handlesArr);
    std::vector<at::Tensor> tensors;
    tensors.reserve(handles.size());
    for (auto h : handles) {
        tensors.push_back(unboxTensor(h));
    }
    return boxTensor(at::stack(tensors, dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_chunk(JNIEnv* env, jclass, jlong h, jlong chunks, jlong dim) {
    QUIRKY_TRY
    auto parts = unboxTensor(h).chunk(chunks, dim);
    std::vector<jlong> outHandles;
    outHandles.reserve(parts.size());
    for (auto& p : parts) {
        outHandles.push_back(boxTensor(std::move(p)));
    }
    jlongArray arr = env->NewLongArray(static_cast<jsize>(outHandles.size()));
    env->SetLongArrayRegion(arr, 0, static_cast<jsize>(outHandles.size()), outHandles.data());
    return arr;
    QUIRKY_CATCH(nullptr)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_pad(
    JNIEnv* env, jclass, jlong h, jlongArray padArr, jstring modeStr, jdouble value
) {
    QUIRKY_TRY
    auto pads = toLongVec(env, padArr);
    std::string mode = toStdString(env, modeStr);
    if (mode.empty() || mode == "constant") {
        return boxTensor(at::constant_pad_nd(unboxTensor(h), pads, value));
    }
    return boxTensor(at::pad(unboxTensor(h), pads, mode, value));
    QUIRKY_CATCH(0)
}

// ===================== Elementwise & Math =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_add(JNIEnv* env, jclass, jlong a, jlong b, jdouble alpha) {
    QUIRKY_TRY
    return boxTensor(at::add(unboxTensor(a), unboxTensor(b), alpha));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_sub(JNIEnv* env, jclass, jlong a, jlong b, jdouble alpha) {
    QUIRKY_TRY
    return boxTensor(at::sub(unboxTensor(a), unboxTensor(b), alpha));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_mul(JNIEnv* env, jclass, jlong a, jlong b) {
    QUIRKY_TRY
    return boxTensor(at::mul(unboxTensor(a), unboxTensor(b)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_div(JNIEnv* env, jclass, jlong a, jlong b) {
    QUIRKY_TRY
    return boxTensor(at::div(unboxTensor(a), unboxTensor(b)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_addcmul(
    JNIEnv* env, jclass, jlong self, jlong t1, jlong t2, jdouble value
) {
    QUIRKY_TRY
    return boxTensor(at::addcmul(unboxTensor(self), unboxTensor(t1), unboxTensor(t2), value));
    QUIRKY_CATCH(0)
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_addcmulInplace(
    JNIEnv* env, jclass, jlong self, jlong t1, jlong t2, jdouble value
) {
    QUIRKY_TRY
    unboxTensor(self).addcmul_(unboxTensor(t1), unboxTensor(t2), value);
    QUIRKY_CATCH_VOID
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_siluInplace(
    JNIEnv* env, jclass, jlong self
) {
    QUIRKY_TRY
    at::silu_(unboxTensor(self));
    QUIRKY_CATCH_VOID
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_addScalar(JNIEnv* env, jclass, jlong a, jdouble s) {
    QUIRKY_TRY
    return boxTensor(at::add(unboxTensor(a), s));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_mulScalar(JNIEnv* env, jclass, jlong a, jdouble s) {
    QUIRKY_TRY
    return boxTensor(at::mul(unboxTensor(a), s));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_powScalar(JNIEnv* env, jclass, jlong a, jdouble exp) {
    QUIRKY_TRY
    return boxTensor(at::pow(unboxTensor(a), exp));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_unaryOp(JNIEnv* env, jclass, jlong a, jint op) {
    QUIRKY_TRY
    const auto& x = unboxTensor(a);
    switch (op) {
        case 0: return boxTensor(at::neg(x));
        case 1: return boxTensor(at::abs(x));
        case 2: return boxTensor(at::sqrt(x));
        case 3: return boxTensor(at::rsqrt(x));
        case 4: return boxTensor(at::exp(x));
        case 5: return boxTensor(at::log(x));
        case 6: return boxTensor(at::sin(x));
        case 7: return boxTensor(at::cos(x));
        case 8: return boxTensor(at::tanh(x));
        case 9: return boxTensor(at::silu(x));
        case 10: return boxTensor(at::gelu(x, "none"));
        case 11: return boxTensor(at::gelu(x, "tanh"));
        case 12: return boxTensor(at::relu(x));
        case 13: return boxTensor(at::sigmoid(x));
        case 14: return boxTensor(at::erf(x));
        case 15: return boxTensor(at::floor(x));
        case 16: return boxTensor(at::ceil(x));
        case 17: return boxTensor(at::round(x));
        default: throw std::runtime_error("Unknown unaryOp code: " + std::to_string(op));
    }
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_clamp(
    JNIEnv* env, jclass, jlong a, jdouble minVal, jboolean hasMin, jdouble maxVal, jboolean hasMax
) {
    QUIRKY_TRY
    std::optional<at::Scalar> mn = (hasMin == JNI_TRUE) ? std::optional<at::Scalar>(minVal) : std::nullopt;
    std::optional<at::Scalar> mx = (hasMax == JNI_TRUE) ? std::optional<at::Scalar>(maxVal) : std::nullopt;
    return boxTensor(at::clamp(unboxTensor(a), mn, mx));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_softmax(JNIEnv* env, jclass, jlong a, jlong dim) {
    QUIRKY_TRY
    return boxTensor(at::softmax(unboxTensor(a), dim));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_mean(
    JNIEnv* env, jclass, jlong a, jlongArray dimsArr, jboolean keepDim
) {
    QUIRKY_TRY
    auto dims = toLongVec(env, dimsArr);
    if (dims.empty()) {
        return boxTensor(at::mean(unboxTensor(a)));
    }
    return boxTensor(at::mean(unboxTensor(a), dims, keepDim == JNI_TRUE));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_sum(
    JNIEnv* env, jclass, jlong a, jlongArray dimsArr, jboolean keepDim
) {
    QUIRKY_TRY
    auto dims = toLongVec(env, dimsArr);
    if (dims.empty()) {
        return boxTensor(at::sum(unboxTensor(a)));
    }
    return boxTensor(at::sum(unboxTensor(a), dims, keepDim == JNI_TRUE));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_argmax(JNIEnv* env, jclass, jlong a, jlong dim, jboolean keepDim) {
    QUIRKY_TRY
    return boxTensor(at::argmax(unboxTensor(a), dim, keepDim == JNI_TRUE));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_where(
    JNIEnv* env, jclass, jlong cond, jlong x, jlong y
) {
    QUIRKY_TRY
    return boxTensor(at::where(unboxTensor(cond), unboxTensor(x), unboxTensor(y)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_tril(JNIEnv* env, jclass, jlong a, jlong diagonal) {
    QUIRKY_TRY
    return boxTensor(at::tril(unboxTensor(a), diagonal));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_triu(JNIEnv* env, jclass, jlong a, jlong diagonal) {
    QUIRKY_TRY
    return boxTensor(at::triu(unboxTensor(a), diagonal));
    QUIRKY_CATCH(0)
}

// ===================== Linear Algebra & NN Ops =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_matmul(JNIEnv* env, jclass, jlong a, jlong b) {
    QUIRKY_TRY
    return boxTensor(at::matmul(unboxTensor(a), unboxTensor(b)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_outer(JNIEnv* env, jclass, jlong a, jlong b) {
    QUIRKY_TRY
    return boxTensor(at::outer(unboxTensor(a), unboxTensor(b)));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_linear(
    JNIEnv* env, jclass, jlong input, jlong weight, jlong bias
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    const auto& w = unboxTensor(weight);
    at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type())
        ? w : w.to(x.options());
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        at::Tensor bCast = (b.device() == x.device() && b.scalar_type() == x.scalar_type())
            ? b : b.to(x.options());
        return boxTensor(at::linear(x, wCast, bCast));
    }
    return boxTensor(at::linear(x, wCast));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_conv2d(
    JNIEnv* env, jclass,
    jlong input, jlong weight, jlong bias,
    jlong strideH, jlong strideW,
    jlong padH, jlong padW,
    jlong dilH, jlong dilW,
    jlong groups
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    const auto& w = unboxTensor(weight);
    at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type())
        ? w : w.to(x.options());
    std::optional<at::Tensor> bOpt;
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type())
            ? b : b.to(x.options());
    }
    return boxTensor(at::conv2d(x, wCast, bOpt, {strideH, strideW}, {padH, padW}, {dilH, dilW}, groups));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_conv3d(
    JNIEnv* env, jclass,
    jlong input, jlong weight, jlong bias,
    jlong sT, jlong sH, jlong sW,
    jlong pT, jlong pH, jlong pW,
    jlong dT, jlong dH, jlong dW,
    jlong groups
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    const auto& w = unboxTensor(weight);
    at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type())
        ? w : w.to(x.options());
    std::optional<at::Tensor> bOpt;
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type())
            ? b : b.to(x.options());
    }
    return boxTensor(at::conv3d(x, wCast, bOpt, {sT, sH, sW}, {pT, pH, pW}, {dT, dH, dW}, groups));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_groupNorm(
    JNIEnv* env, jclass, jlong input, jlong numGroups, jlong weight, jlong bias, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    std::optional<at::Tensor> wOpt;
    std::optional<at::Tensor> bOpt;
    if (weight != 0) {
        const auto& w = unboxTensor(weight);
        wOpt = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
    }
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type()) ? b : b.to(x.options());
    }
    return boxTensor(at::group_norm(x, numGroups, wOpt, bOpt, eps, /*cudnn_enabled=*/true));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_layerNorm(
    JNIEnv* env, jclass, jlong input, jlongArray normalizedShapeArr, jlong weight, jlong bias, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    auto normShape = toLongVec(env, normalizedShapeArr);
    std::optional<at::Tensor> wOpt;
    std::optional<at::Tensor> bOpt;
    if (weight != 0) {
        const auto& w = unboxTensor(weight);
        wOpt = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
    }
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type()) ? b : b.to(x.options());
    }
    return boxTensor(at::layer_norm(x, normShape, wOpt, bOpt, eps, /*cudnn_enable=*/true));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_rmsNorm(
    JNIEnv* env, jclass, jlong input, jlong weight, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    std::vector<int64_t> normShape = {x.size(-1)};
    std::optional<at::Tensor> wOpt;
    if (weight != 0) {
        const auto& w = unboxTensor(weight);
        wOpt = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
    }
    return boxTensor(at::rms_norm(x, normShape, wOpt, eps));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_l2Normalize(
    JNIEnv* env, jclass, jlong input, jlong dim, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    at::Tensor x32 = x.to(at::kFloat);
    at::Tensor denom = at::linalg_vector_norm(x32, 2.0, std::vector<int64_t>{dim}, true).clamp_min_(eps);
    x32.div_(denom);
    return boxTensor(x32.to(x.scalar_type()));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_embedding(
    JNIEnv* env, jclass, jlong weight, jlong indices
) {
    QUIRKY_TRY
    const auto& w = unboxTensor(weight);
    const auto& idx = unboxTensor(indices);
    at::Tensor idxDev = (idx.device() == w.device()) ? idx : idx.to(w.device());
    return boxTensor(at::embedding(w, idxDev));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_scaledDotProductAttention(
    JNIEnv* env, jclass, jlong qH, jlong kH, jlong vH, jlong maskH, jboolean isCausal, jdouble scale, jboolean hasScale
) {
    QUIRKY_TRY
    const auto& qIn = unboxTensor(qH);
    const auto& kIn = unboxTensor(kH);
    const auto& vIn = unboxTensor(vH);
    // Fused SDPA kernels (Flash, Memory-Efficient, cuDNN) require last-dim stride == 1.
    // Non-contiguous last dim (e.g. VAE [B, 1, C, HW].transpose(2, 3)) otherwise silently
    // falls back to O(L^2) math SDPA and allocates tens of GiB on high-res images.
    at::Tensor q = (qIn.dim() >= 1 && qIn.stride(-1) != 1) ? qIn.contiguous() : qIn;
    at::Tensor k = (kIn.dim() >= 1 && kIn.stride(-1) != 1) ? kIn.contiguous() : kIn;
    at::Tensor v = (vIn.dim() >= 1 && vIn.stride(-1) != 1) ? vIn.contiguous() : vIn;
    std::optional<at::Tensor> maskOpt;
    if (maskH != 0) {
        const auto& m = unboxTensor(maskH);
        maskOpt = (m.device() == q.device()) ? m : m.to(q.device());
    }
    std::optional<double> scaleOpt = (hasScale == JNI_TRUE) ? std::optional<double>(scale) : std::nullopt;
    // Enable GQA automatically if num_heads(q) != num_heads(k)
    bool enableGqa = (q.dim() == 4 && k.dim() == 4 && q.size(1) != k.size(1));
    return boxTensor(at::scaled_dot_product_attention(
        q, k, v, maskOpt, /*dropout_p=*/0.0, isCausal == JNI_TRUE, scaleOpt, enableGqa
    ));
    QUIRKY_CATCH(0)
}

// ===================== Comfy Kitchen Native INT8 Attention (via dlopen) =====================
namespace {

#ifdef QUIRKY_HAS_CUDA
using LaunchQuantQkFn = void (*)(
    const void*, void*, void*,
    const void*, void*, void*,
    int, int, int, int, int, int,
    int, int, int, int,
    int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t,
    int, void*, cudaStream_t
);

using LaunchQuantVFn = void (*)(
    const void*, void*, void*,
    int, int, int, int, int,
    int64_t, int64_t, int64_t,
    int, cudaStream_t
);

using LaunchInt8AttnFn = void (*)(
    const void*, const void*, const void*, void*,
    const void*, const void*, const void*,
    const void*, int64_t, int64_t, int64_t, int64_t, int,
    int, int, int, int, int, int, int,
    int64_t, int, int64_t,
    int64_t, int, int64_t,
    int64_t, int64_t, int,
    int64_t, int, int64_t,
    float, int, cudaStream_t, const float*
);

using LaunchCutlassInt8DeqFn = bool (*)(
    const void*, const void*, const void*, const void*,
    const void*, void*,
    int64_t, int64_t, int64_t,
    int, cudaStream_t
);

struct ComfyKitchenInt8AttnApi {
    bool initialized = false;
    bool available = false;
    bool cutlassInt8Available = false;
    void* handle = nullptr;
    LaunchQuantQkFn launchQuantQk = nullptr;
    LaunchQuantVFn launchQuantV = nullptr;
    LaunchInt8AttnFn launchAttn = nullptr;
    LaunchCutlassInt8DeqFn launchCutlassInt8 = nullptr;
    std::mutex mu;
};

ComfyKitchenInt8AttnApi g_ckInt8Attn;

bool ensureComfyKitchenInt8AttnLoaded() {
    std::lock_guard<std::mutex> lock(g_ckInt8Attn.mu);
    if (g_ckInt8Attn.initialized) return g_ckInt8Attn.available;
    g_ckInt8Attn.initialized = true;

#ifdef _WIN32
    return false;
#else
    if (!at::cuda::is_available()) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return false;
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) return false;

    std::vector<std::string> candidates;
    if (const char* envLib = std::getenv("QUIRKY_KITCHEN_LIB"); envLib && *envLib) {
        candidates.emplace_back(envLib);
    }
    if (const char* envDir = std::getenv("QUIRKY_KITCHEN_DIR"); envDir && *envDir) {
        candidates.emplace_back(std::string(envDir) + "/backends/cuda/_C.abi3.so");
        candidates.emplace_back(std::string(envDir) + "/_C.abi3.so");
    }
    if (const char* rootDir = std::getenv("QUIRKY_ROOT_DIR"); rootDir && *rootDir) {
        candidates.emplace_back(std::string(rootDir) + "/runtime/comfy_kitchen/backends/cuda/_C.abi3.so");
    }
    candidates.emplace_back("runtime/comfy_kitchen/backends/cuda/_C.abi3.so");
    if (const char* torchDir = std::getenv("QUIRKY_TORCH_DIR"); torchDir && *torchDir) {
        candidates.emplace_back(std::string(torchDir) + "/../comfy_kitchen/backends/cuda/_C.abi3.so");
    }
    if (const char* torchLib = std::getenv("QUIRKY_TORCH_LIB"); torchLib && *torchLib) {
        candidates.emplace_back(std::string(torchLib) + "/../../comfy_kitchen/backends/cuda/_C.abi3.so");
    }
    if (const char* condaPrefix = std::getenv("CONDA_PREFIX"); condaPrefix && *condaPrefix) {
        for (const char* py : {"python3.12", "python3.11", "python3.13", "python3.10"}) {
            candidates.emplace_back(std::string(condaPrefix) + "/lib/" + py + "/site-packages/comfy_kitchen/backends/cuda/_C.abi3.so");
        }
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        for (const char* py : {"python3.12", "python3.11", "python3.13"}) {
            candidates.emplace_back(std::string(home) + "/miniconda3/envs/comfyui/lib/" + py + "/site-packages/comfy_kitchen/backends/cuda/_C.abi3.so");
            candidates.emplace_back(std::string(home) + "/miniforge3/envs/comfyui/lib/" + py + "/site-packages/comfy_kitchen/backends/cuda/_C.abi3.so");
            candidates.emplace_back(std::string(home) + "/ComfyUI/venv/lib/" + py + "/site-packages/comfy_kitchen/backends/cuda/_C.abi3.so");
        }
    }

    for (const auto& path : candidates) {
        if (access(path.c_str(), R_OK) != 0) continue;
        // _C.abi3.so has a few nanobind data relocations (e.g. PyExc_ValueError) resolved at load time;
        // if direct dlopen fails, map libpython's symbol table (WITHOUT initializing Python or GIL).
        void* h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!h) {
            std::vector<std::string> pyLibs;
            auto pos = path.find("/lib/python");
            if (pos != std::string::npos) {
                std::string envLibDir = path.substr(0, pos + 4);
                pyLibs.push_back(envLibDir + "/libpython3.12.so.1.0");
                pyLibs.push_back(envLibDir + "/libpython3.12.so");
                pyLibs.push_back(envLibDir + "/libpython3.11.so.1.0");
                pyLibs.push_back(envLibDir + "/libpython3.so");
            }
            pyLibs.emplace_back("libpython3.14.so.1.0");
            pyLibs.emplace_back("libpython3.13.so.1.0");
            pyLibs.emplace_back("libpython3.12.so.1.0");
            pyLibs.emplace_back("libpython3.11.so.1.0");
            pyLibs.emplace_back("libpython3.10.so.1.0");
            pyLibs.emplace_back("libpython3.so");
            for (const auto& pyLib : pyLibs) {
                if (dlopen(pyLib.c_str(), RTLD_LAZY | RTLD_GLOBAL)) break;
            }
            h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        }
        if (!h) continue;
        auto fQk = reinterpret_cast<LaunchQuantQkFn>(dlsym(h, "launch_quant_qk_per_thread_int8"));
        auto fV = reinterpret_cast<LaunchQuantVFn>(dlsym(h, "launch_quant_v_int8_kernel"));
        auto fAttn = reinterpret_cast<LaunchInt8AttnFn>(dlsym(h, "launch_sage_attn_kernel"));
        auto fCutlassInt8 = reinterpret_cast<LaunchCutlassInt8DeqFn>(dlsym(h, "launch_cutlass_int8_dequant"));
        if (fQk && fV && fAttn) {
            g_ckInt8Attn.handle = h;
            g_ckInt8Attn.launchQuantQk = fQk;
            g_ckInt8Attn.launchQuantV = fV;
            g_ckInt8Attn.launchAttn = fAttn;
            g_ckInt8Attn.launchCutlassInt8 = fCutlassInt8;
            g_ckInt8Attn.cutlassInt8Available = (prop.major >= 8 && fCutlassInt8 != nullptr);
            g_ckInt8Attn.available = true;
            return true;
        }
        dlclose(h);
    }
#endif
    return false;
}

inline int ckAttnDtypeCode(c10::ScalarType st) {
    if (st == at::kFloat) return 0;
    if (st == at::kHalf) return 1;
    if (st == at::kBFloat16) return 2;
    if (st == at::kBool) return 3;
    return -1;
}
#endif

} // namespace

JNIEXPORT jboolean JNICALL Java_ai_quirkyui_torch_NativeTorch_int8AttentionAvailable(JNIEnv*, jclass) {
#ifdef QUIRKY_HAS_CUDA
    return ensureComfyKitchenInt8AttnLoaded() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_int8Sdpa(
    JNIEnv* env, jclass, jlong qH, jlong kH, jlong vH, jlong maskH, jboolean isCausal, jdouble scale, jboolean hasScale
) {
    QUIRKY_TRY
    const auto& qIn = unboxTensor(qH);
    const auto& kIn = unboxTensor(kH);
    const auto& vIn = unboxTensor(vH);

#ifdef QUIRKY_HAS_CUDA
    const bool eligible =
        (isCausal == JNI_FALSE) &&
        qIn.is_cuda() && kIn.is_cuda() && vIn.is_cuda() &&
        qIn.dim() == 4 && kIn.dim() == 4 && vIn.dim() == 4 &&
        qIn.size(3) <= 256 && qIn.size(3) == kIn.size(3) && kIn.size(3) == vIn.size(3) &&
        qIn.size(2) > 0 && kIn.size(2) > 0 &&
        (qIn.size(1) % kIn.size(1) == 0) &&
        ckAttnDtypeCode(qIn.scalar_type()) >= 0 && ckAttnDtypeCode(qIn.scalar_type()) <= 2 &&
        qIn.scalar_type() == kIn.scalar_type() && qIn.scalar_type() == vIn.scalar_type() &&
        ensureComfyKitchenInt8AttnLoaded();

    if (eligible) {
        const int64_t origD = qIn.size(3);
        const int64_t kernelD = (origD <= 64) ? 64 : (origD <= 128 ? 128 : 256);

        at::Tensor q = qIn;
        at::Tensor k = kIn;
        at::Tensor v = vIn;
        if (kernelD != origD) {
            std::vector<int64_t> pads = {0, kernelD - origD};
            q = at::pad(q, pads);
            k = at::pad(k, pads);
            v = at::pad(v, pads);
        }
        if (q.stride(3) != 1) q = q.contiguous();
        if (k.stride(3) != 1) k = k.contiguous();
        if (v.stride(3) != 1) v = v.contiguous();

        const int B = static_cast<int>(q.size(0));
        const int H_q = static_cast<int>(q.size(1));
        const int Lq = static_cast<int>(q.size(2));
        const int H_kv = static_cast<int>(k.size(1));
        const int Lk = static_cast<int>(k.size(2));
        const int D = static_cast<int>(kernelD);

        // Optional 4D attention mask expanded to [B, H_q, Lq, Lk]
        at::Tensor mask4d;
        const void* maskPtr = nullptr;
        int64_t maskSb = 0, maskSh = 0, maskSq = 0, maskSk = 0;
        int maskDtypeCode = -1;
        bool maskOk = true;
        if (maskH != 0) {
            const auto& mRaw = unboxTensor(maskH);
            at::Tensor mDev = (mRaw.device() == q.device()) ? mRaw : mRaw.to(q.device());
            int mCode = ckAttnDtypeCode(mDev.scalar_type());
            if (mCode >= 0 && mCode <= 3) {
                while (mDev.dim() < 4) mDev = mDev.unsqueeze(0);
                if (mDev.dim() == 4) {
                    mask4d = mDev.expand({B, H_q, Lq, Lk});
                    maskPtr = mask4d.data_ptr();
                    maskSb = mask4d.stride(0);
                    maskSh = mask4d.stride(1);
                    maskSq = mask4d.stride(2);
                    maskSk = mask4d.stride(3);
                    maskDtypeCode = mCode;
                } else {
                    maskOk = false;
                }
            } else {
                maskOk = false;
            }
        }

        if (maskOk) {
            const int cta_k = (maskPtr == nullptr && D >= 128 && Lk > 1024) ? 128 : 64;
            const int paddedLk = ((Lk + cta_k - 1) / cta_k) * cta_k;
            const int qScalesPerBlock = (D == 256) ? 64 : 32;
            const int inputDtypeCode = ckAttnDtypeCode(q.scalar_type());
            const c10::ScalarType outSt = (q.scalar_type() == at::kFloat) ? at::kBFloat16 : q.scalar_type();
            const int outputDtypeCode = ckAttnDtypeCode(outSt);
            const float smScale = (hasScale == JNI_TRUE)
                ? static_cast<float>(scale)
                : static_cast<float>(1.0 / std::sqrt(static_cast<double>(origD)));

            auto devOpts = at::TensorOptions().device(q.device());
            at::Tensor qInt8 = at::empty(q.sizes(), devOpts.dtype(at::kChar));
            at::Tensor kInt8 = at::empty(k.sizes(), devOpts.dtype(at::kChar));
            at::Tensor qScale = at::empty({B, H_q, ((Lq + 127) / 128) * qScalesPerBlock}, devOpts.dtype(at::kFloat));
            at::Tensor kScale = at::empty({B, H_kv, ((Lk + cta_k - 1) / cta_k) * 4}, devOpts.dtype(at::kFloat));
            at::Tensor vInt8 = at::empty({static_cast<int64_t>(B) * H_kv * D, paddedLk}, devOpts.dtype(at::kChar));
            at::Tensor vScale = at::empty({static_cast<int64_t>(B) * H_kv * D}, devOpts.dtype(at::kFloat));
            at::Tensor anchorIndices = at::empty({B, H_kv}, devOpts.dtype(at::kInt));
            at::Tensor output = at::empty({B, H_q, Lq, D}, devOpts.dtype(outSt));

            cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
            constexpr int BLKQ = 128;
            const int WARPQ = (D == 256) ? 16 : 32;
            const int BLKK = cta_k;
            const int WARPK = cta_k;

            g_ckInt8Attn.launchQuantQk(
                q.data_ptr(), qInt8.data_ptr(), qScale.data_ptr(),
                k.data_ptr(), kInt8.data_ptr(), kScale.data_ptr(),
                B, H_q, Lq, H_kv, Lk, D,
                BLKQ, WARPQ, BLKK, WARPK,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                inputDtypeCode, anchorIndices.data_ptr(), stream
            );

            g_ckInt8Attn.launchQuantV(
                v.data_ptr(), vInt8.data_ptr(), vScale.data_ptr(),
                B, H_kv, Lk, D, paddedLk,
                v.stride(0), v.stride(1), v.stride(2),
                inputDtypeCode, stream
            );

            const int64_t qiStH = static_cast<int64_t>(Lq) * D;
            const int64_t qiStBz = static_cast<int64_t>(H_q) * qiStH;
            const int64_t kiStH = static_cast<int64_t>(Lk) * D;
            const int64_t kiStBz = static_cast<int64_t>(H_kv) * kiStH;
            const int64_t oStH = qiStH;
            const int64_t oStBz = qiStBz;
            const int vStD = paddedLk;
            const int64_t vStH = static_cast<int64_t>(D) * paddedLk;
            const int64_t vStBz = static_cast<int64_t>(H_kv) * vStH;

            g_ckInt8Attn.launchAttn(
                qInt8.data_ptr(), kInt8.data_ptr(), vInt8.data_ptr(), output.data_ptr(),
                qScale.data_ptr(), kScale.data_ptr(), vScale.data_ptr(),
                maskPtr, maskSb, maskSh, maskSq, maskSk, maskDtypeCode,
                cta_k, B, Lq, Lk, H_q, H_kv, D,
                qiStBz, D, qiStH,
                kiStBz, D, kiStH,
                vStBz, vStH, vStD,
                oStBz, D, oStH,
                smScale, outputDtypeCode, stream, nullptr
            );

            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("comfy_kitchen INT8 attention failed: ") + cudaGetErrorString(err));
            }

            if (kernelD != origD) {
                output = output.slice(-1, 0, origD);
            }
            if (qIn.scalar_type() == at::kFloat) {
                output = output.to(at::kFloat);
            }
            return boxTensor(output);
        }
    }
#endif

    // Fallback to standard PyTorch SDPA (ensure stride(-1) == 1 so fused kernels stay eligible)
    at::Tensor qFb = (qIn.dim() >= 1 && qIn.stride(-1) != 1) ? qIn.contiguous() : qIn;
    at::Tensor kFb = (kIn.dim() >= 1 && kIn.stride(-1) != 1) ? kIn.contiguous() : kIn;
    at::Tensor vFb = (vIn.dim() >= 1 && vIn.stride(-1) != 1) ? vIn.contiguous() : vIn;
    std::optional<at::Tensor> maskOpt;
    if (maskH != 0) {
        const auto& m = unboxTensor(maskH);
        maskOpt = (m.device() == qFb.device()) ? m : m.to(qFb.device());
    }
    std::optional<double> scaleOpt = (hasScale == JNI_TRUE) ? std::optional<double>(scale) : std::nullopt;
    bool enableGqa = (qFb.dim() == 4 && kFb.dim() == 4 && qFb.size(1) != kFb.size(1));
    return boxTensor(at::scaled_dot_product_attention(
        qFb, kFb, vFb, maskOpt, /*dropout_p=*/0.0, isCausal == JNI_TRUE, scaleOpt, enableGqa
    ));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_interpolate2d(
    JNIEnv* env, jclass, jlong input, jlong outH, jlong outW, jstring modeStr, jboolean alignCorners
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    std::string mode = toStdString(env, modeStr);
    std::vector<int64_t> sz = {outH, outW};
    if (mode == "nearest") {
        return boxTensor(at::upsample_nearest2d(x, sz, std::nullopt, std::nullopt));
    } else if (mode == "nearest-exact") {
        return boxTensor(at::_upsample_nearest_exact2d(x, sz, std::nullopt, std::nullopt));
    } else if (mode == "bilinear") {
        return boxTensor(at::upsample_bilinear2d(x, sz, alignCorners == JNI_TRUE, std::nullopt, std::nullopt));
    } else if (mode == "bicubic") {
        return boxTensor(at::upsample_bicubic2d(x, sz, alignCorners == JNI_TRUE, std::nullopt, std::nullopt));
    } else if (mode == "area") {
        return boxTensor(at::adaptive_avg_pool2d(x, sz));
    }
    throw std::runtime_error("Unsupported interpolate2d mode: " + mode);
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_avgPool2d(
    JNIEnv* env, jclass, jlong input, jlong kH, jlong kW, jlong sH, jlong sW
) {
    QUIRKY_TRY
    return boxTensor(at::avg_pool2d(unboxTensor(input), {kH, kW}, {sH, sW}));
    QUIRKY_CATCH(0)
}

// Fused ComfyUI split-half RoPE: x [..., D], freqsCis [..., D/2, 2, 2] (row 0 = [cos, -sin], row 1 = [sin, cos])
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_applyRopeSplitHalf(
    JNIEnv* env, jclass, jlong xH, jlong freqsH
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(xH);
    const auto& freqs = unboxTensor(freqsH);
#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (x.is_cuda() && x.dim() == 4 && freqs.dim() == 6) {
        const int xCode = (x.scalar_type() == at::kBFloat16) ? 2 : (x.scalar_type() == at::kHalf ? 1 : (x.scalar_type() == at::kFloat ? 0 : -1));
        const int64_t B = x.size(0);
        const int64_t L = x.size(1);
        const int64_t H = x.size(2);
        const int64_t D = x.size(3);
        const int64_t ropeB = freqs.size(0);
        if (xCode >= 0 && D > 0 && D <= 256 && (D & 1) == 0 &&
            (ropeB == 1 || ropeB == B) && freqs.size(1) == L && freqs.size(2) == 1 &&
            freqs.size(3) == D / 2 && freqs.size(4) == 2 && freqs.size(5) == 2) {
            at::Tensor xC = (x.stride(3) == 1 && x.stride(2) == D) ? x : x.contiguous();
            at::Tensor f32 = (freqs.device() == x.device() && freqs.scalar_type() == at::kFloat && freqs.is_contiguous())
                ? freqs : freqs.to(at::TensorOptions().device(x.device()).dtype(at::kFloat)).contiguous();
            at::Tensor out = at::empty({B, L, H, D}, xC.options());
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
            quirky_rms_rope_split_half(
                xC.data_ptr(), xC.stride(0), xC.stride(1),
                nullptr, 0, 0,
                nullptr, nullptr,
                f32.data_ptr<float>(), out.data_ptr(), nullptr,
                B, L, H, D, ropeB, xCode, xCode, 0.0f, stream
            );
            return boxTensor(out);
        }
    }
#endif
    at::Tensor x32 = x.to(at::kFloat);
    at::Tensor f32 = (freqs.device() == x.device() && freqs.scalar_type() == at::kFloat)
        ? freqs : freqs.to(at::TensorOptions().device(x.device()).dtype(at::kFloat));
    int64_t half = x32.size(-1) / 2;
    at::Tensor x0 = x32.slice(-1, 0, half);
    at::Tensor x1 = x32.slice(-1, half, half * 2);
    at::Tensor f00 = f32.select(-2, 0).select(-1, 0);
    at::Tensor f01 = f32.select(-2, 0).select(-1, 1);
    at::Tensor f10 = f32.select(-2, 1).select(-1, 0);
    at::Tensor f11 = f32.select(-2, 1).select(-1, 1);
    at::Tensor out0 = x0 * f00 + x1 * f01;
    at::Tensor out1 = x0 * f10 + x1 * f11;
    return boxTensor(at::cat({out0, out1}, -1).to(x.scalar_type()));
    QUIRKY_CATCH(0)
}

// Fused Q/K RMSNorm + Split-Half RoPE in ONE CUDA launch! Returns [outQ, outK].
JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_rmsRopeSplitHalfQK(
    JNIEnv* env, jclass,
    jlong qH, jlong kH, jlong qWeightH, jlong kWeightH, jlong freqsH, jdouble eps
) {
    QUIRKY_TRY
    const auto& q = unboxTensor(qH);
    const auto& k = unboxTensor(kH);
    const auto& freqs = unboxTensor(freqsH);
#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (q.is_cuda() && k.is_cuda() && q.dim() == 4 && k.dim() == 4 && freqs.dim() == 6 &&
        q.sizes() == k.sizes() && q.scalar_type() == k.scalar_type()) {
        const int xCode = (q.scalar_type() == at::kBFloat16) ? 2 : (q.scalar_type() == at::kHalf ? 1 : (q.scalar_type() == at::kFloat ? 0 : -1));
        const int64_t B = q.size(0);
        const int64_t L = q.size(1);
        const int64_t H = q.size(2);
        const int64_t D = q.size(3);
        const int64_t ropeB = freqs.size(0);
        if (xCode >= 0 && D > 0 && D <= 256 && (D & 1) == 0 &&
            (ropeB == 1 || ropeB == B) && freqs.size(1) == L && freqs.size(2) == 1 &&
            freqs.size(3) == D / 2 && freqs.size(4) == 2 && freqs.size(5) == 2) {
            // Zero-copy strided reads directly from packed [B, L, 3*H*D] QKV slices when stride(3)==1 && stride(2)==D!
            at::Tensor qC = (q.stride(3) == 1 && q.stride(2) == D) ? q : q.contiguous();
            at::Tensor kC = (k.stride(3) == 1 && k.stride(2) == D) ? k : k.contiguous();
            at::Tensor f32 = (freqs.device() == q.device() && freqs.scalar_type() == at::kFloat && freqs.is_contiguous())
                ? freqs : freqs.to(at::TensorOptions().device(q.device()).dtype(at::kFloat)).contiguous();

            at::Tensor qwDev, kwDev;
            const void* qwPtr = nullptr;
            const void* kwPtr = nullptr;
            int wCode = xCode;
            if (qWeightH != 0) {
                const auto& qwOrig = unboxTensor(qWeightH);
                qwDev = (qwOrig.device() == q.device() && qwOrig.is_contiguous()) ? qwOrig : qwOrig.to(q.device()).contiguous();
                wCode = (qwDev.scalar_type() == at::kBFloat16) ? 2 : (qwDev.scalar_type() == at::kHalf ? 1 : (qwDev.scalar_type() == at::kFloat ? 0 : -1));
                if (wCode < 0) { qwDev = qwDev.to(at::kFloat).contiguous(); wCode = 0; }
                qwPtr = qwDev.data_ptr();
            }
            if (kWeightH != 0) {
                const auto& kwOrig = unboxTensor(kWeightH);
                c10::ScalarType targetW = (wCode == 2) ? at::kBFloat16 : (wCode == 1 ? at::kHalf : at::kFloat);
                kwDev = (kwOrig.device() == q.device() && kwOrig.scalar_type() == targetW && kwOrig.is_contiguous())
                    ? kwOrig : kwOrig.to(at::TensorOptions().device(q.device()).dtype(targetW)).contiguous();
                kwPtr = kwDev.data_ptr();
            }

            at::Tensor outQ = at::empty({B, L, H, D}, qC.options());
            at::Tensor outK = at::empty({B, L, H, D}, kC.options());
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();
            quirky_rms_rope_split_half(
                qC.data_ptr(), qC.stride(0), qC.stride(1),
                kC.data_ptr(), kC.stride(0), kC.stride(1),
                qwPtr, kwPtr,
                f32.data_ptr<float>(), outQ.data_ptr(), outK.data_ptr(),
                B, L, H, D, ropeB, xCode, wCode, static_cast<float>(eps), stream
            );
            jlong res[2] = {boxTensor(outQ), boxTensor(outK)};
            jlongArray arr = env->NewLongArray(2);
            env->SetLongArrayRegion(arr, 0, 2, res);
            return arr;
        }
    }
#endif
    auto runOne = [&](const at::Tensor& x, jlong wH) -> at::Tensor {
        at::Tensor cur = x;
        if (wH != 0) {
            const auto& w = unboxTensor(wH);
            at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
            cur = at::rms_norm(cur, {cur.size(-1)}, wCast, eps);
        }
        at::Tensor x32 = cur.to(at::kFloat);
        at::Tensor f32 = (freqs.device() == cur.device() && freqs.scalar_type() == at::kFloat)
            ? freqs : freqs.to(at::TensorOptions().device(cur.device()).dtype(at::kFloat));
        int64_t half = x32.size(-1) / 2;
        at::Tensor x0 = x32.slice(-1, 0, half);
        at::Tensor x1 = x32.slice(-1, half, half * 2);
        at::Tensor f00 = f32.select(-2, 0).select(-1, 0);
        at::Tensor f01 = f32.select(-2, 0).select(-1, 1);
        at::Tensor f10 = f32.select(-2, 1).select(-1, 0);
        at::Tensor f11 = f32.select(-2, 1).select(-1, 1);
        return at::cat({x0 * f00 + x1 * f01, x0 * f10 + x1 * f11}, -1).to(cur.scalar_type());
    };
    jlong res[2] = {boxTensor(runOne(q, qWeightH)), boxTensor(runOne(k, kWeightH))};
    jlongArray arr = env->NewLongArray(2);
    env->SetLongArrayRegion(arr, 0, 2, res);
    return arr;
    QUIRKY_CATCH(nullptr)
}

// Fused LayerNorm(x, elementwise_affine=False, eps) * (1 + scale) + shift
// x: [B, T, H, W, D] or [B, S, D]; scale, shift: broadcastable with [BT, ..., D] having BT*D elements.
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_adaLayerNorm(
    JNIEnv* env, jclass, jlong xH, jlong scaleH, jlong shiftH, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(xH);
    const auto& scale = unboxTensor(scaleH);
    const auto& shift = unboxTensor(shiftH);
#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (x.is_cuda() && x.dim() >= 2) {
        const int xCode = (x.scalar_type() == at::kBFloat16) ? 2 : (x.scalar_type() == at::kHalf ? 1 : (x.scalar_type() == at::kFloat ? 0 : -1));
        const int64_t D = x.size(-1);
        const int64_t BT = (scale.numel() >= D && scale.numel() % D == 0) ? (scale.numel() / D) : 0;
        const int64_t totalRows = x.numel() / std::max<int64_t>(1, D);
        if (xCode >= 0 && BT > 0 && shift.numel() == scale.numel() && totalRows % BT == 0) {
            const int64_t S = totalRows / BT;
            at::Tensor xC = x.is_contiguous() ? x : x.contiguous();
            at::Tensor scDev = (scale.device() == x.device() && scale.is_contiguous()) ? scale : scale.to(x.device()).contiguous();
            int modCode = (scDev.scalar_type() == at::kBFloat16) ? 2 : (scDev.scalar_type() == at::kHalf ? 1 : (scDev.scalar_type() == at::kFloat ? 0 : -1));
            if (modCode < 0) { scDev = scDev.to(at::kFloat).contiguous(); modCode = 0; }
            c10::ScalarType modSt = (modCode == 2) ? at::kBFloat16 : (modCode == 1 ? at::kHalf : at::kFloat);
            at::Tensor shDev = (shift.device() == x.device() && shift.scalar_type() == modSt && shift.is_contiguous())
                ? shift : shift.to(at::TensorOptions().device(x.device()).dtype(modSt)).contiguous();
            at::Tensor out = at::empty_like(xC);
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
            quirky_adaln(
                xC.data_ptr(), scDev.data_ptr(), shDev.data_ptr(), out.data_ptr(),
                BT, S, D, xCode, modCode, static_cast<float>(eps), stream
            );
            return boxTensor(out);
        }
    }
#endif
    at::Tensor normed = at::layer_norm(x, {x.size(-1)}, std::nullopt, std::nullopt, eps, /*cudnn_enable=*/true);
    at::Tensor sc = (scale.device() == x.device() && scale.scalar_type() == x.scalar_type()) ? scale : scale.to(x.options());
    at::Tensor sh = (shift.device() == x.device() && shift.scalar_type() == x.scalar_type()) ? shift : shift.to(x.options());
    return boxTensor(normed * (sc + 1.0) + sh);
    QUIRKY_CATCH(0)
}

// Fused RMSNorm(x, weight, eps) * (1 + scale) + shift (used by MOSS-Image modulatedRmsNorm!)
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_adaRmsNorm(
    JNIEnv* env, jclass, jlong xH, jlong weightH, jlong scaleH, jlong shiftH, jdouble eps
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(xH);
    const auto& scale = unboxTensor(scaleH);
    const auto& shift = unboxTensor(shiftH);
#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (x.is_cuda() && x.dim() >= 2) {
        const int xCode = (x.scalar_type() == at::kBFloat16) ? 2 : (x.scalar_type() == at::kHalf ? 1 : (x.scalar_type() == at::kFloat ? 0 : -1));
        const int64_t D = x.size(-1);
        const int64_t BT = (scale.numel() >= D && scale.numel() % D == 0) ? (scale.numel() / D) : 0;
        const int64_t totalRows = x.numel() / std::max<int64_t>(1, D);
        if (xCode >= 0 && BT > 0 && shift.numel() == scale.numel() && totalRows % BT == 0) {
            const int64_t S = totalRows / BT;
            at::Tensor xC = x.is_contiguous() ? x : x.contiguous();
            at::Tensor wDev;
            const void* wPtr = nullptr;
            int wCode = xCode;
            if (weightH != 0) {
                const auto& wOrig = unboxTensor(weightH);
                wDev = (wOrig.device() == x.device() && wOrig.is_contiguous()) ? wOrig : wOrig.to(x.device()).contiguous();
                wCode = (wDev.scalar_type() == at::kBFloat16) ? 2 : (wDev.scalar_type() == at::kHalf ? 1 : (wDev.scalar_type() == at::kFloat ? 0 : -1));
                if (wCode < 0) { wDev = wDev.to(at::kFloat).contiguous(); wCode = 0; }
                wPtr = wDev.data_ptr();
            }
            at::Tensor scDev = (scale.device() == x.device() && scale.is_contiguous()) ? scale : scale.to(x.device()).contiguous();
            int modCode = (scDev.scalar_type() == at::kBFloat16) ? 2 : (scDev.scalar_type() == at::kHalf ? 1 : (scDev.scalar_type() == at::kFloat ? 0 : -1));
            if (modCode < 0) { scDev = scDev.to(at::kFloat).contiguous(); modCode = 0; }
            c10::ScalarType modSt = (modCode == 2) ? at::kBFloat16 : (modCode == 1 ? at::kHalf : at::kFloat);
            at::Tensor shDev = (shift.device() == x.device() && shift.scalar_type() == modSt && shift.is_contiguous())
                ? shift : shift.to(at::TensorOptions().device(x.device()).dtype(modSt)).contiguous();
            at::Tensor out = at::empty_like(xC);
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
            quirky_rms_adaln(
                xC.data_ptr(), wPtr, scDev.data_ptr(), shDev.data_ptr(), out.data_ptr(),
                BT, S, D, xCode, wCode, modCode, static_cast<float>(eps), stream
            );
            return boxTensor(out);
        }
    }
#endif
    std::optional<at::Tensor> wOpt;
    if (weightH != 0) {
        const auto& w = unboxTensor(weightH);
        wOpt = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
    }
    at::Tensor normed = at::rms_norm(x, {x.size(-1)}, wOpt, eps);
    at::Tensor sc = (scale.device() == x.device() && scale.scalar_type() == x.scalar_type()) ? scale : scale.to(x.options());
    at::Tensor sh = (shift.device() == x.device() && shift.scalar_type() == x.scalar_type()) ? shift : shift.to(x.options());
    return boxTensor(normed * (sc + 1.0) + sh);
    QUIRKY_CATCH(0)
}

// ===================== INT8 W8A8 ConvRot, Conv1d, SiTU, GatedDeltaRule =====================

namespace {

std::mutex g_hadamardMutex;
std::map<std::tuple<int64_t, int, int, int>, at::Tensor> g_hadamardCache;

// Exact ComfyUI / comfy-kitchen Regular Hadamard H_G (power of 4, symmetric orthogonal, H^T = H)
at::Tensor getHadamardMatrix(int64_t groupSize, const c10::Device& device, c10::ScalarType dtype) {
    auto key = std::make_tuple(groupSize, static_cast<int>(device.type()), static_cast<int>(device.index()), static_cast<int>(dtype));
    std::lock_guard<std::mutex> lock(g_hadamardMutex);
    auto it = g_hadamardCache.find(key);
    if (it != g_hadamardCache.end()) {
        return it->second;
    }

    float h4Data[16] = {
         1.f,  1.f,  1.f, -1.f,
         1.f,  1.f, -1.f,  1.f,
         1.f, -1.f,  1.f,  1.f,
        -1.f,  1.f,  1.f,  1.f
    };
    at::Tensor h4 = at::from_blob(h4Data, {4, 4}, at::TensorOptions().dtype(at::kFloat)).clone();
    at::Tensor h = h4;
    int64_t cur = 4;
    while (cur < groupSize) {
        h = at::kron(h, h4);
        cur *= 4;
    }
    h = (h / std::sqrt(static_cast<double>(groupSize))).to(at::TensorOptions().device(device).dtype(dtype)).contiguous();
    g_hadamardCache.emplace(key, h);
    return h;
}

at::Tensor rotateLastDim(const at::Tensor& x, int64_t groupSize) {
    auto origSizes = x.sizes().vec();
    int64_t feat = origSizes.back();
    if (feat % groupSize != 0) {
        throw std::runtime_error("ConvRot feature dim " + std::to_string(feat) + " not divisible by groupSize " + std::to_string(groupSize));
    }
    int64_t nGroups = feat / groupSize;
    at::Tensor h = getHadamardMatrix(groupSize, x.device(), x.scalar_type());
    at::Tensor grouped = x.reshape({-1, nGroups, groupSize});
    at::Tensor rot = at::matmul(grouped, h);
    return rot.reshape(origSizes);
}

inline int64_t roundUpInt64(int64_t v, int64_t align) {
    return ((v + align - 1) / align) * align;
}

inline int scalarTypeToKernelCode(c10::ScalarType st) {
    if (st == at::kBFloat16) return 2;
    if (st == at::kHalf) return 1;
    if (st == at::kFloat) return 0;
    return -1;
}

// Hardware INT8 TensorCore GEMM: A [M, K] (int8 row-major) @ B [K, N] (int8 col-major qW.t()) -> INT32 [M, N]
at::Tensor int8MatmulAccumulate(const at::Tensor& aIn, const at::Tensor& bIn) {
    int64_t origM = aIn.size(0);
    int64_t k = aIn.size(1);
    int64_t origN = bIn.size(1);

    if (!aIn.is_cuda()) {
        return at::matmul(aIn.to(at::kFloat), bIn.to(at::kFloat));
    }

    at::Tensor a = aIn.is_contiguous() ? aIn : aIn.contiguous();
    at::Tensor b = bIn;

    // cuBLASLt at::_int_mm requires M > 16, K & N multiples of 8,
    // row-major A [M, K], and prefers column-major B [K, N] (= qW.transpose(0, 1) with ZERO copy!).
    int64_t paddedM = (origM <= 16 || (origM & 7) != 0) ? roundUpInt64(std::max<int64_t>(origM, 32), 8) : origM;
    if (paddedM != origM) {
        a = at::cat({a, at::zeros({paddedM - origM, k}, a.options())}, 0);
    }
    int64_t paddedK = roundUpInt64(k, 8);
    if (paddedK != k) {
        a = at::cat({a, at::zeros({a.size(0), paddedK - k}, a.options())}, 1);
        b = at::cat({b, at::zeros({paddedK - k, b.size(1)}, b.options())}, 0);
    }
    int64_t paddedN = roundUpInt64(origN, 8);
    if (paddedN != origN) {
        b = at::cat({b, at::zeros({b.size(0), paddedN - origN}, b.options())}, 1);
    }

    // Preserve column-major layout (stride(0) == 1 && stride(1) == paddedK) with ZERO copy!
    const bool bIsColMajor = (b.stride(0) == 1 && b.stride(1) == b.size(0));
    const bool bIsRowMajor = b.is_contiguous();
    if (!bIsColMajor && !bIsRowMajor) {
        b = b.contiguous();
    }

    at::Tensor acc = at::_int_mm(a, b); // INT32 [paddedM, paddedN]
    return acc;
}

} // namespace

#ifdef QUIRKY_HAS_CUDA_KERNELS
namespace {

// Executes a single INT8 GEMM + dequant/bias/cast epilogue given pre-quantized xQ [M, K] and xScale [M].
// Prefers __dp4a GEMV for M <= 8, CUTLASS SM80+ fused INT8->BF16/FP16/FP32 GEMM (zero INT32 buffer!) for M > 8,
// and seamlessly falls back to cuBLASLt at::_int_mm + quirky_int32_epilogue.
at::Tensor int8GemmDequantCuda(
    const at::Tensor& xQ,
    const at::Tensor& xScale,
    const at::Tensor& qW,
    const at::Tensor& wScaleOrig,
    jlong biasH,
    c10::ScalarType outDtype,
    int outCode,
    int64_t m,
    int64_t inFeatures,
    cudaStream_t stream
) {
    const int64_t outFeatures = qW.size(0);
    at::Tensor qWDev = (qW.device() == xQ.device()) ? qW : qW.to(xQ.device());
    if (!qWDev.is_contiguous()) qWDev = qWDev.contiguous();

    at::Tensor wScaleDev = (wScaleOrig.device() == xQ.device()) ? wScaleOrig : wScaleOrig.to(xQ.device());
    int wsCode = scalarTypeToKernelCode(wScaleDev.scalar_type());
    if (wsCode < 0) {
        wScaleDev = wScaleDev.to(at::kFloat);
        wsCode = 0;
    }
    if (!wScaleDev.is_contiguous()) wScaleDev = wScaleDev.contiguous();

    at::Tensor biasDev;
    const void* biasPtr = nullptr;
    int biasCode = 0;
    if (biasH != 0) {
        const auto& bOrig = unboxTensor(biasH);
        biasDev = (bOrig.device() == xQ.device()) ? bOrig : bOrig.to(xQ.device());
        biasCode = scalarTypeToKernelCode(biasDev.scalar_type());
        if (biasCode < 0) {
            biasDev = biasDev.to(at::kFloat);
            biasCode = 0;
        }
        if (!biasDev.is_contiguous()) biasDev = biasDev.contiguous();
        biasPtr = biasDev.data_ptr();
    }

    at::Tensor out2d = at::empty({m, outFeatures}, at::TensorOptions().device(xQ.device()).dtype(outDtype));

    if (m <= 8) {
        quirky_int8_gemv(
            xQ.data_ptr<int8_t>(),
            qWDev.data_ptr<int8_t>(),
            xScale.data_ptr<float>(),
            wScaleDev.data_ptr(),
            wScaleDev.numel(),
            wsCode,
            biasPtr,
            biasCode,
            out2d.data_ptr(),
            m, outFeatures, inFeatures, outCode, stream
        );
        return out2d;
    }

    // Fast path: CUTLASS SM80+ INT8 TensorCore GEMM with fused scale + bias + cast epilogue (zero INT32 buffer!)
    if (ensureComfyKitchenInt8AttnLoaded() && g_ckInt8Attn.cutlassInt8Available) {
        at::Tensor wsF32 = (wsCode == 0) ? wScaleDev : wScaleDev.to(at::kFloat).contiguous();
        if (wsF32.numel() != outFeatures) {
            wsF32 = wsF32.reshape({-1}).expand({outFeatures}).contiguous();
        }
        at::Tensor biasCutlass;
        const void* biasCutlassPtr = nullptr;
        if (biasPtr != nullptr) {
            if (biasDev.scalar_type() == outDtype && biasDev.is_contiguous()) {
                biasCutlassPtr = biasDev.data_ptr();
            } else {
                biasCutlass = biasDev.to(outDtype).contiguous();
                biasCutlassPtr = biasCutlass.data_ptr();
            }
        }
        bool usedCutlass = g_ckInt8Attn.launchCutlassInt8(
            xQ.data_ptr(),
            qWDev.data_ptr(),
            xScale.data_ptr<float>(),
            wsF32.data_ptr<float>(),
            biasCutlassPtr,
            out2d.data_ptr(),
            m, outFeatures, inFeatures,
            outCode, stream
        );
        if (usedCutlass) {
            return out2d;
        }
    }

    // Fallback: cuBLASLt INT8 TensorCore GEMM -> INT32 + vectorized epilogue
    at::Tensor acc = int8MatmulAccumulate(xQ, qWDev.transpose(0, 1));
    quirky_int32_epilogue(
        acc.data_ptr<int32_t>(),
        acc.stride(0),
        xScale.data_ptr<float>(),
        wScaleDev.data_ptr(),
        wScaleDev.numel(),
        wsCode,
        biasPtr,
        biasCode,
        out2d.data_ptr(),
        m, outFeatures, outCode, stream
    );
    return out2d;
}

} // namespace
#endif

namespace {

at::Tensor int8LinearImpl(
    const at::Tensor& xOrig,
    const at::Tensor& qW,
    const at::Tensor& wScaleOrig,
    jlong biasH,
    jboolean convrot,
    jlong convrotGroupSize,
    jint outDtypeCode,
    jint inputAct
) {
    c10::ScalarType outDtype = outDtypeCode >= 0 ? toScalarType(outDtypeCode) : xOrig.scalar_type();
    auto origSizes = xOrig.sizes().vec();
    const bool isSitu = (inputAct == 3);
    int64_t rawFeatures = origSizes.back();
    int64_t inFeatures = isSitu ? (rawFeatures / 2) : rawFeatures;
    int64_t outFeatures = qW.size(0);
    at::Tensor x2d = xOrig.reshape({-1, rawFeatures});
    int64_t m = x2d.size(0);

#ifdef QUIRKY_HAS_CUDA_KERNELS
    const int xCode = scalarTypeToKernelCode(x2d.scalar_type());
    const int outCode = scalarTypeToKernelCode(outDtype);
    const bool canUseFusedConvrot = (convrot == JNI_TRUE && convrotGroupSize == 256 && (inFeatures % 256 == 0) && inFeatures <= 24576);
    const bool canUseFusedQuant = (convrot == JNI_FALSE || convrotGroupSize <= 0);

    if (x2d.is_cuda() && xCode >= 0 && outCode >= 0 && (canUseFusedConvrot || canUseFusedQuant)) {
        if (!x2d.is_contiguous()) {
            x2d = x2d.contiguous();
        }
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(x2d.device().index()).stream();

        at::Tensor xQ = at::empty({m, inFeatures}, at::TensorOptions().device(x2d.device()).dtype(at::kChar));
        at::Tensor xScale = at::empty({m}, at::TensorOptions().device(x2d.device()).dtype(at::kFloat));

        if (isSitu) {
            if (canUseFusedConvrot) {
                quirky_convrot256_quant_int8_situ(
                    x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                    m, inFeatures, xCode, stream
                );
            } else {
                quirky_quant_int8_rowwise_situ(
                    x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                    m, inFeatures, xCode, stream
                );
            }
        } else if (canUseFusedConvrot) {
            quirky_convrot256_quant_int8_act(
                x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                m, inFeatures, xCode, inputAct, stream
            );
        } else {
            quirky_quant_int8_rowwise_act(
                x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                m, inFeatures, xCode, inputAct, stream
            );
        }

        at::Tensor out2d = int8GemmDequantCuda(xQ, xScale, qW, wScaleOrig, biasH, outDtype, outCode, m, inFeatures, stream);
        origSizes.back() = outFeatures;
        return out2d.reshape(origSizes);
    }
#endif

    // Generic fallback (CPU or non-256 ConvRot group size)
    at::Tensor x = xOrig;
    if (isSitu) {
        auto halves = x.chunk(2, -1);
        at::Tensor g = (4.0 * at::tanh(halves[1] / 4.0)) * at::sigmoid(halves[1]);
        at::Tensor h = 25.0 * at::tanh(halves[0] / 25.0);
        x = g * h;
    } else if (inputAct == 1) {
        x = at::gelu(x, "none");
    } else if (inputAct == 2) {
        x = at::silu(x);
    }
    if (convrot == JNI_TRUE && convrotGroupSize > 0) {
        x = rotateLastDim(x, convrotGroupSize);
    }
    x2d = x.reshape({-1, inFeatures});

    at::Tensor absMax = std::get<0>(x2d.abs().max(-1, /*keepdim=*/true));
    at::Tensor xScale = (absMax.to(at::kFloat) / 127.0).clamp_min(1e-30);
    at::Tensor xQ = (x2d.to(at::kFloat) / xScale).round().clamp(-128.0, 127.0).to(at::kChar);

    at::Tensor qWDev = (qW.device() == xQ.device()) ? qW : qW.to(xQ.device());
    at::Tensor wScale = wScaleOrig.to(at::TensorOptions().device(xQ.device()).dtype(at::kFloat)).reshape({1, -1});

    at::Tensor acc = int8MatmulAccumulate(xQ, qWDev.transpose(0, 1));
    if (acc.size(0) != m || acc.size(1) != outFeatures) {
        acc = acc.slice(0, 0, m).slice(1, 0, outFeatures);
    }

    at::Tensor out2d = at::empty({m, outFeatures}, at::TensorOptions().device(xQ.device()).dtype(outDtype));
    int64_t chunkRows = std::max<int64_t>(1, std::min<int64_t>(m, (64LL * 1024 * 1024) / std::max<int64_t>(1, outFeatures * 4)));

    std::optional<at::Tensor> biasCast;
    if (biasH != 0) {
        const auto& b = unboxTensor(biasH);
        biasCast = b.to(at::TensorOptions().device(xQ.device()).dtype(at::kFloat)).reshape({1, outFeatures});
    }

    for (int64_t start = 0; start < m; start += chunkRows) {
        int64_t end = std::min(m, start + chunkRows);
        at::Tensor chunk = acc.slice(0, start, end).to(at::kFloat);
        at::Tensor xs = xScale.slice(0, start, end);
        chunk.mul_(xs).mul_(wScale);
        if (biasCast.has_value()) {
            chunk.add_(biasCast.value());
        }
        out2d.slice(0, start, end).copy_(chunk.to(outDtype));
    }

    origSizes.back() = outFeatures;
    return out2d.reshape(origSizes);
}

} // namespace

// INT8 W8A8 Linear with optional online ConvRot Hadamard rotation!
// Uses fused CUDA ConvRot-FWHT + INT8 quantization, CUTLASS SM80+ fused INT8 GEMM (zero INT32 buffer!)
// or __dp4a GEMV for M<=8, with fallback to cuBLASLt at::_int_mm + vectorized epilogue.
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_int8Linear(
    JNIEnv* env, jclass,
    jlong inputH, jlong qWeightH, jlong weightScaleH, jlong biasH,
    jboolean convrot, jlong convrotGroupSize, jint outDtypeCode
) {
    QUIRKY_TRY
    return boxTensor(int8LinearImpl(
        unboxTensor(inputH), unboxTensor(qWeightH), unboxTensor(weightScaleH),
        biasH, convrot, convrotGroupSize, outDtypeCode, /*inputAct=*/0
    ));
    QUIRKY_CATCH(0)
}

// INT8 W8A8 Linear with fused input activation (inputAct: 0=none, 1=exact GELU, 2=SiLU)
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_int8LinearAct(
    JNIEnv* env, jclass,
    jlong inputH, jlong qWeightH, jlong weightScaleH, jlong biasH,
    jboolean convrot, jlong convrotGroupSize, jint outDtypeCode, jint inputAct
) {
    QUIRKY_TRY
    return boxTensor(int8LinearImpl(
        unboxTensor(inputH), unboxTensor(qWeightH), unboxTensor(weightScaleH),
        biasH, convrot, convrotGroupSize, outDtypeCode, inputAct
    ));
    QUIRKY_CATCH(0)
}

// Shared-input multi-output INT8 W8A8 Linear: quantizes (and ConvRot-rotates) x ONCE and computes K outputs!
// Ideal for self-attention Q/K/V and cross-attention K/V sharing identical normalized input.
JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_int8LinearMulti(
    JNIEnv* env, jclass,
    jlong inputH, jlongArray qWeightsArr, jlongArray weightScalesArr, jlongArray biasesArr,
    jboolean convrot, jlong convrotGroupSize, jint outDtypeCode, jint inputAct
) {
    QUIRKY_TRY
    const auto& xOrig = unboxTensor(inputH);
    auto qWeightHs = toLongVec(env, qWeightsArr);
    auto wScaleHs = toLongVec(env, weightScalesArr);
    auto biasHs = toLongVec(env, biasesArr);
    const size_t count = qWeightHs.size();
    c10::ScalarType outDtype = outDtypeCode >= 0 ? toScalarType(outDtypeCode) : xOrig.scalar_type();
    auto origSizes = xOrig.sizes().vec();
    int64_t inFeatures = origSizes.back();
    at::Tensor x2d = xOrig.reshape({-1, inFeatures});
    int64_t m = x2d.size(0);

    std::vector<jlong> outHandles(count, 0);

#ifdef QUIRKY_HAS_CUDA_KERNELS
    const int xCode = scalarTypeToKernelCode(x2d.scalar_type());
    const int outCode = scalarTypeToKernelCode(outDtype);
    const bool canUseFusedConvrot = (convrot == JNI_TRUE && convrotGroupSize == 256 && (inFeatures % 256 == 0) && inFeatures <= 24576);
    const bool canUseFusedQuant = (convrot == JNI_FALSE || convrotGroupSize <= 0);

    if (x2d.is_cuda() && xCode >= 0 && outCode >= 0 && (canUseFusedConvrot || canUseFusedQuant)) {
        if (!x2d.is_contiguous()) {
            x2d = x2d.contiguous();
        }
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(x2d.device().index()).stream();

        at::Tensor xQ = at::empty({m, inFeatures}, at::TensorOptions().device(x2d.device()).dtype(at::kChar));
        at::Tensor xScale = at::empty({m}, at::TensorOptions().device(x2d.device()).dtype(at::kFloat));

        if (canUseFusedConvrot) {
            quirky_convrot256_quant_int8_act(
                x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                m, inFeatures, xCode, inputAct, stream
            );
        } else {
            quirky_quant_int8_rowwise_act(
                x2d.data_ptr(), xQ.data_ptr<int8_t>(), xScale.data_ptr<float>(),
                m, inFeatures, xCode, inputAct, stream
            );
        }

        for (size_t i = 0; i < count; ++i) {
            const auto& qW = unboxTensor(qWeightHs[i]);
            const auto& wS = unboxTensor(wScaleHs[i]);
            jlong bH = (i < biasHs.size()) ? biasHs[i] : 0;
            at::Tensor out2d = int8GemmDequantCuda(xQ, xScale, qW, wS, bH, outDtype, outCode, m, inFeatures, stream);
            auto outSizes = origSizes;
            outSizes.back() = qW.size(0);
            outHandles[i] = boxTensor(out2d.reshape(outSizes));
        }

        jlongArray arr = env->NewLongArray(static_cast<jsize>(count));
        env->SetLongArrayRegion(arr, 0, static_cast<jsize>(count), outHandles.data());
        return arr;
    }
#endif

    for (size_t i = 0; i < count; ++i) {
        jlong bH = (i < biasHs.size()) ? biasHs[i] : 0;
        outHandles[i] = boxTensor(int8LinearImpl(
            xOrig, unboxTensor(qWeightHs[i]), unboxTensor(wScaleHs[i]),
            bH, convrot, convrotGroupSize, outDtypeCode, inputAct
        ));
    }
    jlongArray arr = env->NewLongArray(static_cast<jsize>(count));
    env->SetLongArrayRegion(arr, 0, static_cast<jsize>(count), outHandles.data());
    return arr;
    QUIRKY_CATCH(nullptr)
}

// INT8 ConvRot Embedding lookup: indexes ONLY requested token rows, scales, and un-rotates via H_G.
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_int8Embedding(
    JNIEnv* env, jclass,
    jlong qWeightH, jlong weightScaleH, jlong indicesH, jlong convrotGroupSize, jint outDtypeCode
) {
    QUIRKY_TRY
    const auto& qW = unboxTensor(qWeightH);
    const auto& wScale = unboxTensor(weightScaleH);
    const auto& idx = unboxTensor(indicesH);
    c10::ScalarType outDtype = toScalarType(outDtypeCode);

    at::Tensor idxDev = (idx.device() == qW.device()) ? idx : idx.to(qW.device());
    at::Tensor x = at::embedding(qW, idxDev).to(at::kFloat);
    if (wScale.dim() >= 2) {
        at::Tensor sDev = (wScale.device() == qW.device()) ? wScale : wScale.to(qW.device());
        x = x * at::embedding(sDev, idxDev).to(at::kFloat);
    } else {
        x = x * wScale.to(at::TensorOptions().device(qW.device()).dtype(at::kFloat));
    }
    if (convrotGroupSize > 0) {
        x = rotateLastDim(x, convrotGroupSize);
    }
    return boxTensor(x.to(outDtype));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_conv1d(
    JNIEnv* env, jclass,
    jlong inputH, jlong weightH, jlong biasH,
    jlong stride, jlong padding, jlong dilation, jlong groups
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(inputH);
    const auto& w = unboxTensor(weightH);
    at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type()) ? w : w.to(x.options());
    std::optional<at::Tensor> bOpt;
    if (biasH != 0) {
        const auto& b = unboxTensor(biasH);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type()) ? b : b.to(x.options());
    }
    return boxTensor(at::conv1d(x, wCast, bOpt, {stride}, {padding}, {dilation}, groups));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_softplus(JNIEnv* env, jclass, jlong aH) {
    QUIRKY_TRY
    return boxTensor(at::softplus(unboxTensor(aH)));
    QUIRKY_CATCH(0)
}

// MOSS-Image SiTU soft-capped gated activation: (4*tanh(gate/4)*sigmoid(gate)) * (25*tanh(hidden/25))
// Uses single-kernel fused CUDA path (supporting strided chunk(2, -1) views with zero copy!).
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_situ(JNIEnv* env, jclass, jlong hiddenH, jlong gateH) {
    QUIRKY_TRY
    const auto& hidden = unboxTensor(hiddenH);
    const auto& gate = unboxTensor(gateH);
#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (hidden.is_cuda() && gate.is_cuda() && hidden.sizes() == gate.sizes() &&
        hidden.scalar_type() == gate.scalar_type() && hidden.dim() >= 2) {
        const int code = scalarTypeToKernelCode(hidden.scalar_type());
        const int64_t K = hidden.size(-1);
        const int64_t M = hidden.numel() / std::max<int64_t>(1, K);
        // Check 2D-flattenable last-dim-contiguous layout (covers contiguous AND chunk(2, -1) on [B, L, 2K]!)
        auto checkFlattenable = [&](const at::Tensor& t, int64_t& rowStride) -> bool {
            if (t.stride(-1) != 1) return false;
            int nd = t.dim();
            rowStride = t.stride(nd - 2);
            for (int d = nd - 3; d >= 0; --d) {
                if (t.size(d) > 1 && t.stride(d) != t.stride(d + 1) * t.size(d + 1)) return false;
            }
            return true;
        };
        int64_t hRowStride = 0, gRowStride = 0;
        if (code >= 0 && checkFlattenable(hidden, hRowStride) && checkFlattenable(gate, gRowStride)) {
            at::Tensor out = at::empty(hidden.sizes(), hidden.options());
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden.device().index()).stream();
            quirky_situ(hidden.data_ptr(), hRowStride, gate.data_ptr(), gRowStride, out.data_ptr(), M, K, code, stream);
            return boxTensor(out);
        }
    }
#endif
    at::Tensor g = (4.0 * at::tanh(gate / 4.0)) * at::sigmoid(gate);
    at::Tensor h = 25.0 * at::tanh(hidden / 25.0);
    return boxTensor(g * h);
    QUIRKY_CATCH(0)
}

// Exact C++ ATen port of Qwen3.5 torch_chunk_gated_delta_rule (zero JNI overhead in chunk loop!)
// Inputs: q [B, L, H, Dk], k [B, L, H, Dk], v [B, L, H, Dv], g [B, L, H], beta [B, L, H]
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_chunkGatedDeltaRule(
    JNIEnv* env, jclass,
    jlong qH, jlong kH, jlong vH, jlong gH, jlong betaH, jlong chunkSize
) {
    QUIRKY_TRY
    const auto& qIn = unboxTensor(qH);
    const auto& kIn = unboxTensor(kH);
    const auto& vIn = unboxTensor(vH);
    const auto& gIn = unboxTensor(gH);
    const auto& betaIn = unboxTensor(betaH);
    c10::ScalarType initialDtype = qIn.scalar_type();

    // L2 normalize q and k along head_dim (-1)
    auto l2Norm = [](const at::Tensor& t) {
        at::Tensor t32 = t.to(at::kFloat);
        at::Tensor denom = at::linalg_vector_norm(t32, 2.0, std::vector<int64_t>{-1}, true).clamp_min(1e-12);
        return t32 / denom;
    };

    at::Tensor query = l2Norm(qIn).transpose(1, 2).contiguous();
    at::Tensor key = l2Norm(kIn).transpose(1, 2).contiguous();
    at::Tensor value = vIn.transpose(1, 2).contiguous().to(at::kFloat);
    at::Tensor beta = betaIn.transpose(1, 2).contiguous().to(at::kFloat);
    at::Tensor g = gIn.transpose(1, 2).contiguous().to(at::kFloat);

    int64_t B = key.size(0);
    int64_t H = key.size(1);
    int64_t L = key.size(2);
    int64_t Dk = key.size(3);
    int64_t Dv = value.size(3);
    int64_t C = chunkSize;
    int64_t padSize = (C - (L % C)) % C;

    if (padSize > 0) {
        query = at::constant_pad_nd(query, {0, 0, 0, padSize}, 0.0);
        key = at::constant_pad_nd(key, {0, 0, 0, padSize}, 0.0);
        value = at::constant_pad_nd(value, {0, 0, 0, padSize}, 0.0);
        beta = at::constant_pad_nd(beta, {0, padSize}, 0.0);
        g = at::constant_pad_nd(g, {0, padSize}, 0.0);
    }

    int64_t totalL = L + padSize;
    int64_t numChunks = totalL / C;
    query = query * (1.0 / std::sqrt(static_cast<double>(Dk)));

    at::Tensor vBeta = value * beta.unsqueeze(-1);
    at::Tensor kBeta = key * beta.unsqueeze(-1);

    query = query.reshape({B, H, numChunks, C, Dk});
    key = key.reshape({B, H, numChunks, C, Dk});
    value = value.reshape({B, H, numChunks, C, Dv});
    kBeta = kBeta.reshape({B, H, numChunks, C, Dk});
    vBeta = vBeta.reshape({B, H, numChunks, C, Dv});
    g = g.reshape({B, H, numChunks, C});

    auto boolOpts = at::TensorOptions().dtype(at::kBool).device(query.device());
    at::Tensor maskDiag0 = at::triu(at::ones({C, C}, boolOpts), 0);
    at::Tensor maskDiag1 = at::triu(at::ones({C, C}, boolOpts), 1);

    g = g.cumsum(-1);
    at::Tensor decayMask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril();
    at::Tensor attn = -(at::matmul(kBeta, key.transpose(-1, -2)) * decayMask).masked_fill(maskDiag0, 0.0);

    for (int64_t i = 1; i < C; ++i) {
        at::Tensor row = attn.select(-2, i).slice(-1, 0, i).clone();
        at::Tensor sub = attn.slice(-2, 0, i).slice(-1, 0, i).clone();
        attn.select(-2, i).slice(-1, 0, i).copy_(row + (row.unsqueeze(-1) * sub).sum(-2));
    }
    attn = attn + at::eye(C, attn.options());

    at::Tensor valProj = at::matmul(attn, vBeta);
    at::Tensor kCumdecay = at::matmul(attn, kBeta * g.exp().unsqueeze(-1));

    at::Tensor state = at::zeros({B, H, Dk, Dv}, valProj.options());
    at::Tensor coreOut = at::zeros_like(valProj);

    for (int64_t i = 0; i < numChunks; ++i) {
        at::Tensor qi = query.select(2, i);
        at::Tensor ki = key.select(2, i);
        at::Tensor vi = valProj.select(2, i);
        at::Tensor gi = g.select(2, i);
        at::Tensor dmi = decayMask.select(2, i);

        at::Tensor chunkAttn = (at::matmul(qi, ki.transpose(-1, -2)) * dmi).masked_fill(maskDiag1, 0.0);
        at::Tensor vPrime = at::matmul(kCumdecay.select(2, i), state);
        at::Tensor vNew = vi - vPrime;
        at::Tensor attnInter = at::matmul(qi * gi.exp().unsqueeze(-1), state);
        coreOut.select(2, i).copy_(attnInter + at::matmul(chunkAttn, vNew));

        at::Tensor gLast = gi.select(-1, C - 1);
        at::Tensor kScaled = ki * (gLast.unsqueeze(-1) - gi).exp().unsqueeze(-1);
        state = state * gLast.exp().unsqueeze(-1).unsqueeze(-1) + at::matmul(kScaled.transpose(-1, -2), vNew);
    }

    coreOut = coreOut.reshape({B, H, totalL, Dv}).slice(2, 0, L).transpose(1, 2).contiguous().to(initialDtype);
    return boxTensor(std::move(coreOut));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_convTranspose2d(
    JNIEnv* env, jclass,
    jlong input, jlong weight, jlong bias,
    jlong strideH, jlong strideW,
    jlong padH, jlong padW,
    jlong outPadH, jlong outPadW,
    jlong dilH, jlong dilW,
    jlong groups
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    const auto& w = unboxTensor(weight);
    at::Tensor wCast = (w.device() == x.device() && w.scalar_type() == x.scalar_type())
        ? w : w.to(x.options());
    std::optional<at::Tensor> bOpt;
    if (bias != 0) {
        const auto& b = unboxTensor(bias);
        bOpt = (b.device() == x.device() && b.scalar_type() == x.scalar_type())
            ? b : b.to(x.options());
    }
    return boxTensor(at::conv_transpose2d(
        x, wCast, bOpt,
        {strideH, strideW},
        {padH, padW},
        {outPadH, outPadW},
        groups,
        {dilH, dilW}
    ));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_maxPool2d(
    JNIEnv* env, jclass, jlong input, jlong kH, jlong kW, jlong sH, jlong sW, jlong pH, jlong pW
) {
    QUIRKY_TRY
    return boxTensor(at::max_pool2d(unboxTensor(input), {kH, kW}, {sH, sW}, {pH, pW}));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fftLowPass2d(
    JNIEnv* env, jclass, jlong input, jdouble cutoff
) {
    QUIRKY_TRY
    const auto& x = unboxTensor(input);
    if (cutoff >= 0.5) {
        return boxTensor(x.clone());
    }
    auto origDtype = x.scalar_type();
    at::Tensor x32 = x.to(at::kFloat);
    int64_t H = x32.size(-2);
    int64_t W = x32.size(-1);
    at::Tensor freq = at::fft_rfft2(x32, std::nullopt, {-2, -1}, "ortho");
    auto opts = at::TensorOptions().device(x32.device()).dtype(at::kFloat);
    at::Tensor fy = at::fft_fftfreq(H, 1.0, opts).unsqueeze(1);
    at::Tensor fx = at::fft_rfftfreq(W, 1.0, opts).unsqueeze(0);
    at::Tensor radius = at::sqrt(fy * fy + fx * fx);
    const double c = std::max(cutoff, 1e-6);
    at::Tensor mask = 1.0 / (1.0 + at::pow(radius / c, 4.0));
    at::Tensor filtered = freq * mask;
    at::Tensor out = at::fft_irfft2(filtered, std::optional<at::IntArrayRef>({H, W}), {-2, -1}, "ortho");
    return boxTensor(out.to(origDtype));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fp8Linear(
    JNIEnv* env, jclass,
    jlong inputH,
    jlong qWeightH,
    jlong weightScaleH,
    jlong inputScaleH,
    jlong biasH,
    jint outDtypeCode,
    jint inputAct
) {
    QUIRKY_TRY
    at::Tensor x = unboxTensor(inputH);
    const at::Tensor& qW = unboxTensor(qWeightH);
    const auto outDtype = (outDtypeCode >= 0) ? toScalarType(outDtypeCode) : x.scalar_type();

    // Optional fused pre-activation matching WeightStore.linear(..., inputAct)
    if (inputAct == 1) {
        x = at::gelu(x, "none");
    } else if (inputAct == 2) {
        x = at::silu(x);
    } else if (inputAct == 3) {
        auto chunks = x.chunk(2, -1);
        x = at::silu(chunks[0]) * chunks[1];
    }

    auto origSizes = x.sizes().vec();
    const int64_t inFeatures = origSizes.back();
    const int64_t outFeatures = qW.size(0);
    int64_t m = 1;
    for (size_t i = 0; i + 1 < origSizes.size(); ++i) m *= origSizes[i];
    at::Tensor x2d = x.reshape({m, inFeatures}).contiguous();

    at::Tensor qWDev = (qW.device() == x2d.device()) ? qW : qW.to(x2d.device());
    std::optional<at::Tensor> bOpt;
    if (biasH != 0) {
        const auto& b = unboxTensor(biasH);
        bOpt = (b.device() == x2d.device() && b.scalar_type() == outDtype)
            ? b : b.to(at::TensorOptions().device(x2d.device()).dtype(outDtype));
    }

    // Hardware FP8 TensorCore GEMM via cuBLASLt at::_scaled_mm on CUDA SM89+
    // Requires: Float8_e4m3fn, 2D row-major A [M, K], col-major B [K, N] (= qW.t()), K & N multiples of 16, scalar scales
    bool usedScaledMm = false;
    at::Tensor y2d;
    if (x2d.is_cuda() &&
        qWDev.scalar_type() == at::kFloat8_e4m3fn &&
        (outDtype == at::kBFloat16 || outDtype == at::kHalf) &&
        m > 0 && (inFeatures % 16 == 0) && (outFeatures % 16 == 0) &&
        (weightScaleH == 0 || unboxTensor(weightScaleH).numel() == 1) &&
        (inputScaleH == 0 || unboxTensor(inputScaleH).numel() == 1)) {
        try {
            at::Tensor scaleB = (weightScaleH != 0)
                ? unboxTensor(weightScaleH).to(at::TensorOptions().device(x2d.device()).dtype(at::kFloat)).reshape({1})
                : at::ones({1}, at::TensorOptions().device(x2d.device()).dtype(at::kFloat));
            at::Tensor scaleA;
            if (inputScaleH != 0) {
                scaleA = unboxTensor(inputScaleH).to(at::TensorOptions().device(x2d.device()).dtype(at::kFloat)).reshape({1});
            } else {
                at::Tensor amax = x2d.abs().amax().to(at::kFloat);
                scaleA = (amax / 448.0f).clamp_min(1e-12f).reshape({1});
            }
            at::Tensor xFp8 = (x2d.to(at::kFloat) / scaleA).clamp(-448.0, 448.0).to(at::kFloat8_e4m3fn).contiguous();
            at::Tensor qWContig = qWDev.is_contiguous() ? qWDev : qWDev.contiguous();
            y2d = at::_scaled_mm(
                xFp8,
                qWContig.t(),
                scaleA,
                scaleB,
                bOpt,
                std::nullopt,
                outDtype,
                /*use_fast_accum=*/true
            );
            usedScaledMm = true;
        } catch (...) {
            usedScaledMm = false;
        }
    }

    if (!usedScaledMm) {
        // Universal fallback (older GPUs, CPU, E5M2, per-channel scales, or non-16-aligned dims)
        at::Tensor wDense = qWDev.to(outDtype);
        if (weightScaleH != 0) {
            at::Tensor ws = unboxTensor(weightScaleH).to(at::TensorOptions().device(x2d.device()).dtype(outDtype));
            if (ws.numel() == outFeatures && ws.dim() == 1) {
                ws = ws.unsqueeze(1);
            }
            wDense = wDense * ws;
        }
        at::Tensor xCast = (x2d.scalar_type() == outDtype) ? x2d : x2d.to(outDtype);
        y2d = at::linear(xCast, wDense, bOpt);
    }

    origSizes.back() = outFeatures;
    return boxTensor(y2d.reshape(origSizes));
    QUIRKY_CATCH(0)
}

// ===================== SDPA Backend Selector & CUDA Graphs =====================

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_setSdpaBackend(
    JNIEnv* env, jclass, jint mode
) {
    QUIRKY_TRY
    auto& ctx = at::globalContext();
    switch (mode) {
        case 1: // FLASH
            ctx.setSDPUseFlash(true);
            ctx.setSDPUseMemEfficient(false);
            ctx.setSDPUseMath(true);
            ctx.setSDPUseCuDNN(false);
            break;
        case 2: // MEM_EFFICIENT
            ctx.setSDPUseFlash(false);
            ctx.setSDPUseMemEfficient(true);
            ctx.setSDPUseMath(true);
            ctx.setSDPUseCuDNN(false);
            break;
        case 3: // MATH
            ctx.setSDPUseFlash(false);
            ctx.setSDPUseMemEfficient(false);
            ctx.setSDPUseMath(true);
            ctx.setSDPUseCuDNN(false);
            break;
        case 4: // CUDNN
            ctx.setSDPUseFlash(false);
            ctx.setSDPUseMemEfficient(false);
            ctx.setSDPUseMath(true);
            ctx.setSDPUseCuDNN(true);
            break;
        default: // 0 = AUTO
            ctx.setSDPUseFlash(true);
            ctx.setSDPUseMemEfficient(true);
            ctx.setSDPUseMath(true);
            ctx.setSDPUseCuDNN(true);
            break;
    }
    QUIRKY_CATCH()
}

#ifdef QUIRKY_HAS_CUDA
namespace {
struct QuirkyCudaGraph {
    at::cuda::CUDAGraph graph;
    c10::cuda::CUDAStream captureStream;
    std::unique_ptr<c10::cuda::CUDAStreamGuard> activeGuard;
    bool capturing = false;
    bool captured = false;

    QuirkyCudaGraph() : captureStream(c10::cuda::getStreamFromPool(/*isHighPriority=*/false)) {}

    void enterCaptureStream() {
        auto callerStream = c10::cuda::getCurrentCUDAStream();
        at::cuda::CUDAEvent ev;
        ev.record(callerStream);
        ev.block(captureStream);
        activeGuard = std::make_unique<c10::cuda::CUDAStreamGuard>(captureStream);
    }

    void exitCaptureStream() {
        activeGuard.reset();
        auto callerStream = c10::cuda::getCurrentCUDAStream();
        at::cuda::CUDAEvent ev;
        ev.record(captureStream);
        ev.block(callerStream);
    }

    ~QuirkyCudaGraph() {
        if (capturing) {
            try { graph.capture_end(); } catch (...) {}
            capturing = false;
        }
        activeGuard.reset();
        if (captured) {
            try { graph.reset(); } catch (...) {}
            captured = false;
        }
    }
};
} // namespace
#endif

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphCreate(JNIEnv* env, jclass) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (!at::cuda::is_available()) return 0;
    auto* g = new QuirkyCudaGraph();
    return reinterpret_cast<jlong>(g);
#else
    return 0;
#endif
    QUIRKY_CATCH(0)
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphWarmupBegin(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    reinterpret_cast<QuirkyCudaGraph*>(handle)->enterCaptureStream();
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphWarmupEnd(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    reinterpret_cast<QuirkyCudaGraph*>(handle)->exitCaptureStream();
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphCaptureBegin(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    auto* g = reinterpret_cast<QuirkyCudaGraph*>(handle);
    g->enterCaptureStream();
    g->graph.capture_begin();
    g->capturing = true;
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphCaptureEnd(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    auto* g = reinterpret_cast<QuirkyCudaGraph*>(handle);
    try {
        g->graph.capture_end();
        g->capturing = false;
        g->captured = true;
    } catch (...) {
        g->capturing = false;
        g->exitCaptureStream();
        throw;
    }
    g->exitCaptureStream();
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphCaptureAbort(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    auto* g = reinterpret_cast<QuirkyCudaGraph*>(handle);
    if (g->capturing) {
        try { g->graph.capture_end(); } catch (...) {}
        try { g->graph.reset(); } catch (...) {}
        g->capturing = false;
        g->captured = false;
    }
    g->activeGuard.reset();
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphReplay(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    auto* g = reinterpret_cast<QuirkyCudaGraph*>(handle);
    if (!g->captured) return;
    g->graph.replay();
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_cudaGraphDestroy(JNIEnv* env, jclass, jlong handle) {
    QUIRKY_TRY
#ifdef QUIRKY_HAS_CUDA
    if (handle == 0) return;
    delete reinterpret_cast<QuirkyCudaGraph*>(handle);
#endif
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_copyInPlace(JNIEnv* env, jclass, jlong dstH, jlong srcH) {
    QUIRKY_TRY
    auto& dst = unboxTensor(dstH);
    const auto& src = unboxTensor(srcH);
    dst.copy_(src, /*non_blocking=*/true);
    QUIRKY_CATCH()
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_fillScalarInPlace(JNIEnv* env, jclass, jlong dstH, jdouble value) {
    QUIRKY_TRY
    auto& dst = unboxTensor(dstH);
    dst.fill_(value);
    QUIRKY_CATCH()
}

// ===================== On-The-Fly GGUF Dequantization, Linear & Embedding =====================

namespace {

inline float gguf_f16_to_f32_cpu(const uint8_t* p) {
    uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s << 31;
        } else {
            int exp = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --exp; }
            m &= 0x3FFu;
            bits = (s << 31) | (static_cast<uint32_t>(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = (s << 31) | (0xFFu << 23) | (m << 13);
    } else {
        bits = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void gguf_get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void gguf_dequant_cpu(const uint8_t* src, float* dst, int64_t numel, int ggml_type) {
    switch (ggml_type) {
        case 2: { // Q4_0
            int64_t nb = numel / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18;
                float d = gguf_f16_to_f32_cpu(bp);
                float* op = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = bp[2 + j];
                    op[j] = (static_cast<int>(byte & 0x0F) - 8) * d;
                    op[j + 16] = (static_cast<int>(byte >> 4) - 8) * d;
                }
            }
            break;
        }
        case 3: { // Q4_1
            int64_t nb = numel / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 20;
                float d = gguf_f16_to_f32_cpu(bp);
                float m = gguf_f16_to_f32_cpu(bp + 2);
                float* op = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = bp[4 + j];
                    op[j] = static_cast<float>(byte & 0x0F) * d + m;
                    op[j + 16] = static_cast<float>(byte >> 4) * d + m;
                }
            }
            break;
        }
        case 6: { // Q5_0
            int64_t nb = numel / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 22;
                float d = gguf_f16_to_f32_cpu(bp);
                uint32_t qh = static_cast<uint32_t>(bp[2]) | (static_cast<uint32_t>(bp[3]) << 8) |
                              (static_cast<uint32_t>(bp[4]) << 16) | (static_cast<uint32_t>(bp[5]) << 24);
                float* op = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = bp[6 + j];
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    op[j] = (static_cast<int>((byte & 0x0F) | xh0) - 16) * d;
                    op[j + 16] = (static_cast<int>((byte >> 4) | xh1) - 16) * d;
                }
            }
            break;
        }
        case 7: { // Q5_1
            int64_t nb = numel / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 24;
                float d = gguf_f16_to_f32_cpu(bp);
                float m = gguf_f16_to_f32_cpu(bp + 2);
                uint32_t qh = static_cast<uint32_t>(bp[4]) | (static_cast<uint32_t>(bp[5]) << 8) |
                              (static_cast<uint32_t>(bp[6]) << 16) | (static_cast<uint32_t>(bp[7]) << 24);
                float* op = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = bp[8 + j];
                    int xh0 = ((qh >> j) & 1u) << 4;
                    int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    op[j] = static_cast<float>((byte & 0x0F) | xh0) * d + m;
                    op[j + 16] = static_cast<float>((byte >> 4) | xh1) * d + m;
                }
            }
            break;
        }
        case 8: { // Q8_0
            int64_t nb = numel / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34;
                float d = gguf_f16_to_f32_cpu(bp);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* op = dst + b * 32;
                for (int j = 0; j < 32; ++j) op[j] = static_cast<float>(qs[j]) * d;
            }
            break;
        }
        case 10: { // Q2_K
            int64_t nb = numel / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 84;
                const uint8_t* scales = bp;
                const uint8_t* qs = bp + 16;
                float d = gguf_f16_to_f32_cpu(bp + 80);
                float dmin = gguf_f16_to_f32_cpu(bp + 82);
                float* op = dst + b * 256;
                int is = 0, oi = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    const uint8_t* q = qs + (n / 4);
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0F);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) op[oi++] = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0F);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) op[oi++] = dl * static_cast<float>((q[16 + l] >> shift) & 3) - ml;
                        shift += 2;
                    }
                }
            }
            break;
        }
        case 11: { // Q3_K
            int64_t nb = numel / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 110;
                const uint8_t* hm = bp;
                const uint8_t* qs = bp + 32;
                const uint8_t* sc_raw = bp + 96;
                float d_all = gguf_f16_to_f32_cpu(bp + 108);
                uint32_t aux0 = static_cast<uint32_t>(sc_raw[0]) | (static_cast<uint32_t>(sc_raw[1]) << 8) |
                                (static_cast<uint32_t>(sc_raw[2]) << 16) | (static_cast<uint32_t>(sc_raw[3]) << 24);
                uint32_t aux1 = static_cast<uint32_t>(sc_raw[4]) | (static_cast<uint32_t>(sc_raw[5]) << 8) |
                                (static_cast<uint32_t>(sc_raw[6]) << 16) | (static_cast<uint32_t>(sc_raw[7]) << 24);
                uint32_t aux2 = static_cast<uint32_t>(sc_raw[8]) | (static_cast<uint32_t>(sc_raw[9]) << 8) |
                                (static_cast<uint32_t>(sc_raw[10]) << 16) | (static_cast<uint32_t>(sc_raw[11]) << 24);
                const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
                uint32_t s0 = (aux0 & kmask2) | (((aux2 >> 0) & kmask1) << 4);
                uint32_t s1 = (aux1 & kmask2) | (((aux2 >> 2) & kmask1) << 4);
                uint32_t s2 = ((aux0 >> 4) & kmask2) | (((aux2 >> 4) & kmask1) << 4);
                uint32_t s3 = ((aux1 >> 4) & kmask2) | (((aux2 >> 6) & kmask1) << 4);
                int8_t scales[16];
                for (int i = 0; i < 4; ++i) {
                    scales[i]      = static_cast<int8_t>((s0 >> (i * 8)) & 0xFF);
                    scales[i + 4]  = static_cast<int8_t>((s1 >> (i * 8)) & 0xFF);
                    scales[i + 8]  = static_cast<int8_t>((s2 >> (i * 8)) & 0xFF);
                    scales[i + 12] = static_cast<int8_t>((s3 >> (i * 8)) & 0xFF);
                }
                float* op = dst + b * 256;
                int is = 0, oi = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    const uint8_t* q = qs + (n / 4);
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) op[oi++] = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) op[oi++] = dl * static_cast<float>(static_cast<int>((q[16 + l] >> shift) & 3) - ((hm[16 + l] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
            break;
        }
        case 12: { // Q4_K
            int64_t nb = numel / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 144;
                float d = gguf_f16_to_f32_cpu(bp);
                float dmin = gguf_f16_to_f32_cpu(bp + 2);
                const uint8_t* scales = bp + 4;
                const uint8_t* qs = bp + 16;
                float* op = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, mn;
                    gguf_get_scale_min_k4_cpu(is, scales, sc, mn);
                    float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(mn);
                    gguf_get_scale_min_k4_cpu(is + 1, scales, sc, mn);
                    float d2 = d * static_cast<float>(sc), m2 = dmin * static_cast<float>(mn);
                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        op[j + l] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
                        op[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
                    }
                    is += 2;
                }
            }
            break;
        }
        case 13: { // Q5_K
            int64_t nb = numel / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 176;
                float d = gguf_f16_to_f32_cpu(bp);
                float dmin = gguf_f16_to_f32_cpu(bp + 2);
                const uint8_t* scales = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* qs = bp + 48;
                float* op = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, mn;
                    gguf_get_scale_min_k4_cpu(is, scales, sc, mn);
                    float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(mn);
                    gguf_get_scale_min_k4_cpu(is + 1, scales, sc, mn);
                    float d2 = d * static_cast<float>(sc), m2 = dmin * static_cast<float>(mn);
                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        int q1 = (q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                        int q2 = (q[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        op[j + l] = d1 * static_cast<float>(q1) - m1;
                        op[j + 32 + l] = d2 * static_cast<float>(q2) - m2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            break;
        }
        case 14: { // Q6_K
            int64_t nb = numel / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
                float d = gguf_f16_to_f32_cpu(bp + 208);
                float* op = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* qlp = ql + (n / 2);
                    const uint8_t* qhp = qh + (n / 4);
                    const int8_t* scp = sc + (n / 16);
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = static_cast<int>((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                        int q2 = static_cast<int>((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                        int q3 = static_cast<int>((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
                        int q4 = static_cast<int>((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
                        op[n + l]      = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
                        op[n + l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
                        op[n + l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
                        op[n + l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
                    }
                }
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGML quantization type id: " + std::to_string(ggml_type));
    }
}

at::Tensor dequantize_gguf_tensor(
    const at::Tensor& rawBytes,
    int ggmlType,
    const std::vector<int64_t>& shape,
    at::ScalarType outDtype,
    const at::Device& targetDevice
) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;

#ifdef QUIRKY_HAS_CUDA_KERNELS
    if (targetDevice.is_cuda()) {
        at::Tensor rawDev = (rawBytes.device() == targetDevice && rawBytes.is_contiguous())
            ? rawBytes
            : rawBytes.to(targetDevice).contiguous();
        int outCode = (outDtype == at::kBFloat16) ? 2 : (outDtype == at::kHalf ? 1 : 0);
        at::ScalarType kernelDtype = (outCode == 2) ? at::kBFloat16 : (outCode == 1 ? at::kHalf : at::kFloat);
        at::Tensor out = at::empty(shape, at::TensorOptions().device(targetDevice).dtype(kernelDtype));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(targetDevice.index()).stream();
        if (quirky_gguf_dequant_cuda(rawDev.data_ptr<uint8_t>(), out.data_ptr(), numel, ggmlType, outCode, stream)) {
            return (kernelDtype == outDtype) ? out : out.to(outDtype);
        }
    }
#endif

    at::Tensor rawCpu = rawBytes.to(at::kCPU).contiguous();
    at::Tensor outCpu = at::empty(shape, at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
    gguf_dequant_cpu(rawCpu.data_ptr<uint8_t>(), outCpu.data_ptr<float>(), numel, ggmlType);
    if (targetDevice.is_cpu() && outDtype == at::kFloat) return outCpu;
    return outCpu.to(at::TensorOptions().device(targetDevice).dtype(outDtype));
}

} // namespace

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_fromByteArray(
    JNIEnv* env, jclass, jbyteArray data, jlongArray shapeArr
) {
    QUIRKY_TRY
    jsize n = env->GetArrayLength(data);
    auto shape = toLongVec(env, shapeArr);
    at::Tensor t = at::empty(shape, at::TensorOptions().device(at::kCPU).dtype(at::kByte));
    if (n > 0) {
        env->GetByteArrayRegion(data, 0, n, reinterpret_cast<jbyte*>(t.data_ptr<uint8_t>()));
    }
    return boxTensor(t);
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_ggufDequantize(
    JNIEnv* env, jclass, jlong rawH, jint ggmlType, jlongArray shapeArr, jint outDtypeCode
) {
    QUIRKY_TRY
    const auto& raw = unboxTensor(rawH);
    auto shape = toLongVec(env, shapeArr);
    at::ScalarType outDtype = toScalarType(outDtypeCode);
    return boxTensor(dequantize_gguf_tensor(raw, ggmlType, shape, outDtype, raw.device()));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_ggufLinear(
    JNIEnv* env, jclass,
    jlong inputH, jlong rawWeightH, jlong biasH,
    jint ggmlType, jlong outFeatures, jlong inFeatures,
    jint outDtypeCode, jint inputAct
) {
    QUIRKY_TRY
    const auto& xIn = unboxTensor(inputH);
    const auto& rawW = unboxTensor(rawWeightH);
    at::ScalarType outDtype = toScalarType(outDtypeCode);

    at::Tensor x = xIn;
    if (inputAct == 1) {
        x = at::gelu(x);
    } else if (inputAct == 2) {
        x = at::silu(x);
    } else if (inputAct == 3) {
        auto chunks = x.chunk(2, -1);
        x = at::silu(chunks[0]) * chunks[1];
    }
    if (x.scalar_type() != outDtype) {
        x = x.to(outDtype);
    }

    // On-the-fly dequantize ONLY this layer into a short-lived temporary tensor on x's device
    at::Tensor wTemp = dequantize_gguf_tensor(rawW, ggmlType, {outFeatures, inFeatures}, outDtype, x.device());
    std::optional<at::Tensor> bOpt;
    if (biasH != 0) {
        const auto& b = unboxTensor(biasH);
        bOpt = (b.device() == x.device() && b.scalar_type() == outDtype)
            ? b
            : b.to(at::TensorOptions().device(x.device()).dtype(outDtype));
    }
    return boxTensor(at::linear(x, wTemp, bOpt));
    QUIRKY_CATCH(0)
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_ggufEmbedding(
    JNIEnv* env, jclass,
    jlong rawWeightH, jlong indicesH,
    jint ggmlType, jlong vocabSize, jlong embedDim, jint outDtypeCode
) {
    QUIRKY_TRY
    const auto& rawW = unboxTensor(rawWeightH);
    const auto& indices = unboxTensor(indicesH);
    at::ScalarType outDtype = toScalarType(outDtypeCode);

    int blockSize = (ggmlType >= 10) ? 256 : 32;
    int typeBytes = 0;
    switch (ggmlType) {
        case 2: typeBytes = 18; break;
        case 3: typeBytes = 20; break;
        case 6: typeBytes = 22; break;
        case 7: typeBytes = 24; break;
        case 8: typeBytes = 34; break;
        case 10: typeBytes = 84; break;
        case 11: typeBytes = 110; break;
        case 12: typeBytes = 144; break;
        case 13: typeBytes = 176; break;
        case 14: typeBytes = 210; break;
        default: throw std::runtime_error("Unsupported GGML type for embedding: " + std::to_string(ggmlType));
    }
    int64_t rowBytes = (embedDim / blockSize) * typeBytes;
    at::Tensor rawCpu = rawW.to(at::kCPU).contiguous();
    at::Tensor idxCpu = indices.to(at::kCPU, at::kLong).contiguous();
    auto idxShape = idxCpu.sizes().vec();
    int64_t totalIdx = idxCpu.numel();

    std::vector<int64_t> outShape = idxShape;
    outShape.push_back(embedDim);
    at::Tensor outCpu = at::empty(outShape, at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
    const uint8_t* srcBase = rawCpu.data_ptr<uint8_t>();
    const int64_t* idxPtr = idxCpu.data_ptr<int64_t>();
    float* dstBase = outCpu.data_ptr<float>();

    for (int64_t i = 0; i < totalIdx; ++i) {
        int64_t row = std::clamp(idxPtr[i], int64_t(0), vocabSize - 1);
        gguf_dequant_cpu(srcBase + row * rowBytes, dstBase + i * embedDim, embedDim, ggmlType);
    }
    return boxTensor(outCpu.to(at::TensorOptions().device(indices.device()).dtype(outDtype)));
    QUIRKY_CATCH(0)
}

// ===================== ACE Music V1 Flash / Audio / Autoregressive Ops =====================

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_flip(
    JNIEnv* env, jclass, jlong handle, jlongArray dimsArr
) {
    QUIRKY_TRY
    auto dims = toLongVec(env, dimsArr);
    return boxTensor(at::flip(unboxTensor(handle), dims));
    QUIRKY_CATCH(0)
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_sliceCopyInPlace(
    JNIEnv* env, jclass, jlong dstH, jlong dim, jlong start, jlong srcH
) {
    QUIRKY_TRY
    auto& dst = unboxTensor(dstH);
    const auto& src = unboxTensor(srcH);
    int64_t len = src.size(dim);
    dst.slice(dim, start, start + len).copy_(src);
    QUIRKY_CATCH_VOID
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeTorch_sliceAddInPlace(
    JNIEnv* env, jclass, jlong dstH, jlong dim, jlong start, jlong srcH, jdouble alpha
) {
    QUIRKY_TRY
    auto& dst = unboxTensor(dstH);
    const auto& src = unboxTensor(srcH);
    int64_t len = src.size(dim);
    at::Tensor srcCast = (src.device() == dst.device() && src.scalar_type() == dst.scalar_type())
        ? src : src.to(dst.options());
    dst.slice(dim, start, start + len).add_(srcCast, alpha);
    QUIRKY_CATCH_VOID
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_istftRealImag(
    JNIEnv* env, jclass,
    jlong realH, jlong imagH,
    jlong nFft, jlong hopLength, jlong length, jboolean padLastFreqBin
) {
    QUIRKY_TRY
    const auto& rIn = unboxTensor(realH);
    const auto& iIn = unboxTensor(imagH);
    at::Tensor r32 = rIn.to(at::kFloat).contiguous();
    at::Tensor i32 = iIn.to(at::kFloat).contiguous();
    // [B, T_spec, F] -> [B, F, T_spec]
    at::Tensor spec = at::complex(r32, i32).transpose(1, 2).contiguous();
    if (padLastFreqBin == JNI_TRUE) {
        spec = at::constant_pad_nd(spec, {0, 0, 0, 1}, 0.0);
    }
    auto winOpts = at::TensorOptions().device(r32.device()).dtype(at::kFloat);
    at::Tensor window = at::hann_window(nFft, winOpts);
    std::optional<int64_t> lenOpt = (length > 0) ? std::optional<int64_t>(length) : std::nullopt;
    at::Tensor audio = at::istft(
        spec,
        nFft,
        hopLength,
        nFft,
        window,
        /*center=*/true,
        /*normalized=*/false,
        /*onesided=*/true,
        lenOpt,
        /*return_complex=*/false
    );
    return boxTensor(std::move(audio));
    QUIRKY_CATCH(0)
}

// Exact C++ ATen port of Qwen3.5 torch_chunk_gated_delta_rule returning [coreOut, finalState]
JNIEXPORT jlongArray JNICALL Java_ai_quirkyui_torch_NativeTorch_chunkGatedDeltaRuleWithState(
    JNIEnv* env, jclass,
    jlong qH, jlong kH, jlong vH, jlong gH, jlong betaH, jlong initialStateH, jlong chunkSize
) {
    QUIRKY_TRY
    const auto& qIn = unboxTensor(qH);
    const auto& kIn = unboxTensor(kH);
    const auto& vIn = unboxTensor(vH);
    const auto& gIn = unboxTensor(gH);
    const auto& betaIn = unboxTensor(betaH);
    c10::ScalarType initialDtype = qIn.scalar_type();

    auto l2Norm = [](const at::Tensor& t) {
        at::Tensor t32 = t.to(at::kFloat);
        at::Tensor denom = at::linalg_vector_norm(t32, 2.0, std::vector<int64_t>{-1}, true).clamp_min(1e-12);
        return t32 / denom;
    };

    at::Tensor query = l2Norm(qIn).transpose(1, 2).contiguous();
    at::Tensor key = l2Norm(kIn).transpose(1, 2).contiguous();
    at::Tensor value = vIn.transpose(1, 2).contiguous().to(at::kFloat);
    at::Tensor beta = betaIn.transpose(1, 2).contiguous().to(at::kFloat);
    at::Tensor g = gIn.transpose(1, 2).contiguous().to(at::kFloat);

    int64_t B = key.size(0);
    int64_t H = key.size(1);
    int64_t L = key.size(2);
    int64_t Dk = key.size(3);
    int64_t Dv = value.size(3);
    int64_t C = chunkSize;
    int64_t padSize = (C - (L % C)) % C;

    if (padSize > 0) {
        query = at::constant_pad_nd(query, {0, 0, 0, padSize}, 0.0);
        key = at::constant_pad_nd(key, {0, 0, 0, padSize}, 0.0);
        value = at::constant_pad_nd(value, {0, 0, 0, padSize}, 0.0);
        beta = at::constant_pad_nd(beta, {0, padSize}, 0.0);
        g = at::constant_pad_nd(g, {0, padSize}, 0.0);
    }

    int64_t totalL = L + padSize;
    int64_t numChunks = totalL / C;
    query = query * (1.0 / std::sqrt(static_cast<double>(Dk)));

    at::Tensor vBeta = value * beta.unsqueeze(-1);
    at::Tensor kBeta = key * beta.unsqueeze(-1);

    query = query.reshape({B, H, numChunks, C, Dk});
    key = key.reshape({B, H, numChunks, C, Dk});
    value = value.reshape({B, H, numChunks, C, Dv});
    kBeta = kBeta.reshape({B, H, numChunks, C, Dk});
    vBeta = vBeta.reshape({B, H, numChunks, C, Dv});
    g = g.reshape({B, H, numChunks, C});

    auto boolOpts = at::TensorOptions().dtype(at::kBool).device(query.device());
    at::Tensor maskDiag0 = at::triu(at::ones({C, C}, boolOpts), 0);
    at::Tensor maskDiag1 = at::triu(at::ones({C, C}, boolOpts), 1);

    g = g.cumsum(-1);
    at::Tensor decayMask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril();
    at::Tensor attn = -(at::matmul(kBeta, key.transpose(-1, -2)) * decayMask).masked_fill(maskDiag0, 0.0);

    for (int64_t i = 1; i < C; ++i) {
        at::Tensor row = attn.select(-2, i).slice(-1, 0, i).clone();
        at::Tensor sub = attn.slice(-2, 0, i).slice(-1, 0, i).clone();
        attn.select(-2, i).slice(-1, 0, i).copy_(row + (row.unsqueeze(-1) * sub).sum(-2));
    }
    attn = attn + at::eye(C, attn.options());

    at::Tensor valProj = at::matmul(attn, vBeta);
    at::Tensor kCumdecay = at::matmul(attn, kBeta * g.exp().unsqueeze(-1));

    at::Tensor state = (initialStateH != 0)
        ? unboxTensor(initialStateH).to(valProj.options()).clone()
        : at::zeros({B, H, Dk, Dv}, valProj.options());
    at::Tensor coreOut = at::zeros_like(valProj);

    for (int64_t i = 0; i < numChunks; ++i) {
        at::Tensor qi = query.select(2, i);
        at::Tensor ki = key.select(2, i);
        at::Tensor vi = valProj.select(2, i);
        at::Tensor gi = g.select(2, i);
        at::Tensor dmi = decayMask.select(2, i);

        at::Tensor chunkAttn = (at::matmul(qi, ki.transpose(-1, -2)) * dmi).masked_fill(maskDiag1, 0.0);
        at::Tensor vPrime = at::matmul(kCumdecay.select(2, i), state);
        at::Tensor vNew = vi - vPrime;
        at::Tensor attnInter = at::matmul(qi * gi.exp().unsqueeze(-1), state);
        coreOut.select(2, i).copy_(attnInter + at::matmul(chunkAttn, vNew));

        at::Tensor gLast = gi.select(-1, C - 1);
        at::Tensor kScaled = ki * (gLast.unsqueeze(-1) - gi).exp().unsqueeze(-1);
        state = state * gLast.exp().unsqueeze(-1).unsqueeze(-1) + at::matmul(kScaled.transpose(-1, -2), vNew);
    }

    coreOut = coreOut.reshape({B, H, totalL, Dv}).slice(2, 0, L).transpose(1, 2).contiguous().to(initialDtype);
    jlong outHandles[2] = { boxTensor(std::move(coreOut)), boxTensor(std::move(state)) };
    jlongArray arr = env->NewLongArray(2);
    env->SetLongArrayRegion(arr, 0, 2, outHandles);
    return arr;
    QUIRKY_CATCH(nullptr)
}

// Single-step autoregressive GatedDeltaNet decode updating convState & recurrentState in-place.
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_deltanetDecodeStep(
    JNIEnv* env, jclass,
    jlong qkvProjH, jlong zH, jlong aH, jlong bH,
    jlong convWeightH, jlong aLogH, jlong dtBiasH, jlong normWeightH,
    jlong convStateH, jlong recurrentStateH,
    jlong numKeyHeads, jlong numValueHeads, jlong keyHeadDim, jlong valueHeadDim, jdouble eps
) {
    QUIRKY_TRY
    const auto& qkvProj = unboxTensor(qkvProjH);     // [B, 1, conv_dim]
    const auto& z = unboxTensor(zH);                 // [B, 1, val_dim]
    const auto& a = unboxTensor(aH);                 // [B, 1, Hv]
    const auto& b = unboxTensor(bH);                 // [B, 1, Hv]
    const auto& convWeight = unboxTensor(convWeightH); // [conv_dim, 1, K]
    const auto& aLog = unboxTensor(aLogH);           // [Hv]
    const auto& dtBias = unboxTensor(dtBiasH);       // [Hv]
    const auto& normWeight = unboxTensor(normWeightH); // [Dv]
    auto& convState = unboxTensor(convStateH);       // [B, conv_dim, K-1]
    auto& recurrentState = unboxTensor(recurrentStateH); // [B, Hv, Dk, Dv] float32

    const int64_t B = qkvProj.size(0);
    const auto outDtype = qkvProj.scalar_type();
    const int64_t K = convWeight.size(2);

    // 1. Causal depthwise conv1d step + SiLU
    at::Tensor p = qkvProj.transpose(1, 2); // [B, conv_dim, 1]
    at::Tensor win = at::cat({convState, p}, -1); // [B, conv_dim, K]
    convState.copy_(win.slice(-1, 1, K));
    at::Tensor cw = (convWeight.device() == win.device() && convWeight.scalar_type() == win.scalar_type())
        ? convWeight.squeeze(1) : convWeight.squeeze(1).to(win.options());
    at::Tensor mixed = at::silu((win * cw.unsqueeze(0)).sum(-1)); // [B, conv_dim]

    // 2. Split Q, K, V
    const int64_t keyDim = numKeyHeads * keyHeadDim;
    const int64_t valDim = numValueHeads * valueHeadDim;
    at::Tensor q = mixed.slice(-1, 0, keyDim).reshape({B, numKeyHeads, keyHeadDim});
    at::Tensor k = mixed.slice(-1, keyDim, keyDim * 2).reshape({B, numKeyHeads, keyHeadDim});
    at::Tensor v = mixed.slice(-1, keyDim * 2, keyDim * 2 + valDim).reshape({B, numValueHeads, valueHeadDim}).to(at::kFloat);

    if (numValueHeads != numKeyHeads) {
        int64_t rep = numValueHeads / numKeyHeads;
        q = q.repeat_interleave(rep, 1);
        k = k.repeat_interleave(rep, 1);
    }

    auto l2Norm = [](const at::Tensor& t) {
        at::Tensor t32 = t.to(at::kFloat);
        return t32 / at::linalg_vector_norm(t32, 2.0, std::vector<int64_t>{-1}, true).clamp_min(1e-12);
    };
    at::Tensor q32 = l2Norm(q) * (1.0 / std::sqrt(static_cast<double>(keyHeadDim)));
    at::Tensor k32 = l2Norm(k);

    auto f32Opts = at::TensorOptions().device(q32.device()).dtype(at::kFloat);
    at::Tensor gDecay = -aLog.to(f32Opts).exp();
    at::Tensor dtB = dtBias.to(f32Opts);
    at::Tensor g = gDecay * at::softplus(a.squeeze(1).to(at::kFloat) + dtB); // [B, Hv]
    at::Tensor beta = at::sigmoid(b.squeeze(1).to(at::kFloat)); // [B, Hv]

    // 3. Recurrent gated delta rule update (in-place on recurrentState)
    recurrentState.mul_(g.exp().unsqueeze(-1).unsqueeze(-1));
    at::Tensor kvMem = (recurrentState * k32.unsqueeze(-1)).sum(-2); // [B, Hv, Dv]
    at::Tensor delta = (v - kvMem) * beta.unsqueeze(-1); // [B, Hv, Dv]
    recurrentState.add_(k32.unsqueeze(-1) * delta.unsqueeze(-2));
    at::Tensor coreOut = (recurrentState * q32.unsqueeze(-1)).sum(-2).to(outDtype); // [B, Hv, Dv]

    // 4. RMSNormGated (standard RMSNorm without +1, * silu(z))
    at::Tensor nw = (normWeight.device() == coreOut.device() && normWeight.scalar_type() == outDtype)
        ? normWeight : normWeight.to(coreOut.options());
    at::Tensor flat = coreOut.reshape({-1, valueHeadDim});
    at::Tensor rms = at::rsqrt(flat.to(at::kFloat).pow(2).mean(-1, true) + eps).to(outDtype);
    at::Tensor zFlat = (z.scalar_type() == outDtype) ? z.reshape({-1, valueHeadDim}) : z.reshape({-1, valueHeadDim}).to(outDtype);
    at::Tensor normed = (flat * rms * nw) * at::silu(zFlat);
    return boxTensor(normed.reshape({B, 1, valDim}));
    QUIRKY_CATCH(0)
}

// Fast GPU-side repetition penalty + temperature + top-k + top-p sampling returning sampled row index [0..V-1]
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeTorch_sampleLogitsTopKTopP(
    JNIEnv* env, jclass,
    jlong logitsH,
    jlongArray penaltyIndicesArr,
    jfloatArray penaltyScalesArr,
    jint topK,
    jdouble topP,
    jdouble temperature,
    jdouble uniformSample
) {
    QUIRKY_TRY
    at::Tensor logits = unboxTensor(logitsH).reshape({-1}).to(at::kFloat);
    const int64_t V = logits.size(0);

    // Apply sparse repetition penalty on penalized indices if provided
    if (penaltyIndicesArr != nullptr && penaltyScalesArr != nullptr) {
        jsize nPen = env->GetArrayLength(penaltyIndicesArr);
        if (nPen > 0) {
            logits = logits.clone();
            auto pIdxVec = toLongVec(env, penaltyIndicesArr);
            std::vector<float> pScaleVec(nPen);
            env->GetFloatArrayRegion(penaltyScalesArr, 0, nPen, pScaleVec.data());
            at::Tensor idxT = at::from_blob(pIdxVec.data(), {nPen}, at::TensorOptions().dtype(at::kLong)).to(logits.device());
            at::Tensor scT = at::from_blob(pScaleVec.data(), {nPen}, at::TensorOptions().dtype(at::kFloat)).to(logits.device());
            at::Tensor sel = logits.index_select(0, idxT);
            at::Tensor pen = at::where(sel < 0.0, sel * scT, sel / scT);
            logits.index_copy_(0, idxT, pen);
        }
    }

    if (temperature <= 0.0) {
        return logits.argmax().item<int64_t>();
    }

    at::Tensor probs = at::softmax(logits / temperature, -1);
    int64_t k = (topK > 0 && topK < V) ? static_cast<int64_t>(topK) : V;
    auto [vals, indices] = at::topk(probs, k, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);

    // Copy only top-k floats & indices to CPU for exact top-p filtering + draw
    at::Tensor valsCpu = vals.to(at::kCPU).contiguous();
    at::Tensor idxCpu = indices.to(at::kCPU).contiguous();
    const float* vPtr = valsCpu.data_ptr<float>();
    const int64_t* iPtr = idxCpu.data_ptr<int64_t>();

    // Keep tokens where (cumsum - val) < topP * 1.0 (matches ComfyUI: values.cumsum(0)[:k] - values[:k] < p * values.sum())
    double cum = 0.0;
    double keptSum = 0.0;
    std::vector<double> kept(k, 0.0);
    for (int64_t j = 0; j < k; ++j) {
        double vj = static_cast<double>(vPtr[j]);
        if (cum < topP || j == 0) {
            kept[j] = vj;
            keptSum += vj;
        }
        cum += vj;
    }
    if (keptSum <= 0.0) {
        return iPtr[0];
    }
    double target = uniformSample * keptSum;
    double acc = 0.0;
    for (int64_t j = 0; j < k; ++j) {
        acc += kept[j];
        if (acc >= target) {
            return iPtr[j];
        }
    }
    return iPtr[0];
    QUIRKY_CATCH(0)
}

} // extern "C"
