#include <jni.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <ATen/ATen.h>
#ifdef QUIRKY_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

// Exact C signatures matching comfy_aimdo/control.py and comfy_aimdo/model_vbar.py
using fn_plat_init = bool (*)();
using fn_plat_cleanup = void (*)();
using fn_init = bool (*)(int*, uint64_t*, size_t);
using fn_cleanup = void (*)();
using fn_get_devctx = void* (*)(int);
using fn_get_total_vram_usage = uint64_t (*)(void*);
using fn_set_simple_vram_headroom = void (*)(int64_t);
using fn_get_simple_vram_headroom = int64_t (*)();
using fn_set_nvml_pressure = void (*)(bool);
using fn_vbar_allocate = void* (*)(void*, uint64_t, int, void*);
using fn_vbar_get = uint64_t (*)(void*, void*);
using fn_vbar_free = void (*)(void*, void*);
using fn_vbar_fault = int (*)(void*, void*, uint64_t, uint64_t, uint32_t*);
using fn_vbar_unpin = bool (*)(void*, void*, uint64_t, uint64_t);
using fn_vbar_prioritize = void (*)(void*, void*, uint64_t);
using fn_vbar_deprioritize = void (*)(void*, void*);
using fn_vbar_loaded_size = size_t (*)(void*, void*);
using fn_vbar_free_memory = int64_t (*)(void*, void*, uint64_t);
using fn_vbar_set_watermark = bool (*)(void*, void*, uint64_t);
using fn_vbar_set_watermark_limit = void (*)(void*, void*, uint64_t);
using fn_vbar_get_nr_pages = size_t (*)(void*, void*);
using fn_vbars_analyze = uint64_t (*)(void*, bool);
using fn_vbars_reset_watermark_limits = void (*)(void*);
using fn_set_log_level = void (*)();

struct AimdoApi {
    void* handle = nullptr;
    bool devicesInitialized = false;
    fn_plat_init plat_init = nullptr;
    fn_plat_cleanup plat_cleanup = nullptr;
    fn_init init = nullptr;
    fn_cleanup cleanup = nullptr;
    fn_get_devctx get_devctx = nullptr;
    fn_get_total_vram_usage get_total_vram_usage = nullptr;
    fn_set_simple_vram_headroom set_simple_vram_headroom = nullptr;
    fn_get_simple_vram_headroom get_simple_vram_headroom = nullptr;
    fn_set_nvml_pressure set_nvml_pressure = nullptr;
    fn_vbar_allocate vbar_allocate = nullptr;
    fn_vbar_get vbar_get = nullptr;
    fn_vbar_free vbar_free = nullptr;
    fn_vbar_fault vbar_fault = nullptr;
    fn_vbar_unpin vbar_unpin = nullptr;
    fn_vbar_prioritize vbar_prioritize = nullptr;
    fn_vbar_deprioritize vbar_deprioritize = nullptr;
    fn_vbar_loaded_size vbar_loaded_size = nullptr;
    fn_vbar_free_memory vbar_free_memory = nullptr;
    fn_vbar_set_watermark vbar_set_watermark = nullptr;
    fn_vbar_set_watermark_limit vbar_set_watermark_limit = nullptr;
    fn_vbar_get_nr_pages vbar_get_nr_pages = nullptr;
    fn_vbars_analyze vbars_analyze = nullptr;
    fn_vbars_reset_watermark_limits vbars_reset_watermark_limits = nullptr;
};

std::mutex g_aimdoMutex;
AimdoApi g_aimdo;

template <typename T>
bool loadSym(void* lib, const char* name, T& out) {
#ifdef _WIN32
    out = reinterpret_cast<T>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
    out = reinterpret_cast<T>(dlsym(lib, name));
#endif
    return out != nullptr;
}

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL Java_ai_quirkyui_torch_NativeAimdo_loadLibrary(JNIEnv* env, jclass, jstring pathStr) {
    std::lock_guard<std::mutex> lock(g_aimdoMutex);
    if (g_aimdo.handle != nullptr) return JNI_TRUE;
    if (!pathStr) return JNI_FALSE;

    const char* cpath = env->GetStringUTFChars(pathStr, nullptr);
    std::string path(cpath ? cpath : "");
    if (cpath) env->ReleaseStringUTFChars(pathStr, cpath);

#ifdef _WIN32
    void* lib = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
#else
    // Match comfy-aimdo's Linux dlopen flags: RTLD_NOW | RTLD_GLOBAL (258)
    void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
#endif
    if (!lib) {
        return JNI_FALSE;
    }

    bool ok =
        loadSym(lib, "plat_init", g_aimdo.plat_init) &&
        loadSym(lib, "plat_cleanup", g_aimdo.plat_cleanup) &&
        loadSym(lib, "init", g_aimdo.init) &&
        loadSym(lib, "cleanup", g_aimdo.cleanup) &&
        loadSym(lib, "get_devctx", g_aimdo.get_devctx) &&
        loadSym(lib, "get_total_vram_usage", g_aimdo.get_total_vram_usage) &&
        loadSym(lib, "set_simple_vram_headroom", g_aimdo.set_simple_vram_headroom) &&
        loadSym(lib, "get_simple_vram_headroom", g_aimdo.get_simple_vram_headroom) &&
        loadSym(lib, "set_nvml_pressure", g_aimdo.set_nvml_pressure) &&
        loadSym(lib, "vbar_allocate", g_aimdo.vbar_allocate) &&
        loadSym(lib, "vbar_get", g_aimdo.vbar_get) &&
        loadSym(lib, "vbar_free", g_aimdo.vbar_free) &&
        loadSym(lib, "vbar_fault", g_aimdo.vbar_fault) &&
        loadSym(lib, "vbar_unpin", g_aimdo.vbar_unpin) &&
        loadSym(lib, "vbar_prioritize", g_aimdo.vbar_prioritize) &&
        loadSym(lib, "vbar_deprioritize", g_aimdo.vbar_deprioritize) &&
        loadSym(lib, "vbar_loaded_size", g_aimdo.vbar_loaded_size) &&
        loadSym(lib, "vbar_free_memory", g_aimdo.vbar_free_memory) &&
        loadSym(lib, "vbar_set_watermark", g_aimdo.vbar_set_watermark) &&
        loadSym(lib, "vbar_set_watermark_limit", g_aimdo.vbar_set_watermark_limit) &&
        loadSym(lib, "vbar_get_nr_pages", g_aimdo.vbar_get_nr_pages) &&
        loadSym(lib, "vbars_analyze", g_aimdo.vbars_analyze) &&
        loadSym(lib, "vbars_reset_watermark_limits", g_aimdo.vbars_reset_watermark_limits);

    if (!ok) {
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(lib));
#else
        dlclose(lib);
#endif
        g_aimdo = AimdoApi{};
        return JNI_FALSE;
    }

    g_aimdo.handle = lib;

    // Silence aimdo's default VVERBOSE/DEBUG stdout/stderr spam unless explicitly requested via QUIRKY_AIMDO_LOG_LEVEL.
    const char* envLevel = std::getenv("QUIRKY_AIMDO_LOG_LEVEL");
    std::string level = envLevel ? std::string(envLevel) : std::string("warning");
    const char* levelSym = "set_log_level_warning";
    if (level == "none") levelSym = "set_log_level_none";
    else if (level == "critical") levelSym = "set_log_level_critical";
    else if (level == "error") levelSym = "set_log_level_error";
    else if (level == "warning" || level == "warn") levelSym = "set_log_level_warning";
    else if (level == "info") levelSym = "set_log_level_info";
    else if (level == "debug") levelSym = "set_log_level_debug";
    else if (level == "verbose") levelSym = "set_log_level_verbose";
    else if (level == "vverbose") levelSym = "set_log_level_vverbose";
    fn_set_log_level setLogFn = nullptr;
    if (loadSym(lib, levelSym, setLogFn)) {
        setLogFn();
    }

    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL Java_ai_quirkyui_torch_NativeAimdo_initDevice(
    JNIEnv*, jclass, jint deviceId, jlong extraVramHeadroom, jlong simpleVramHeadroom
) {
    std::lock_guard<std::mutex> lock(g_aimdoMutex);
    if (!g_aimdo.handle) return JNI_FALSE;
    if (g_aimdo.devicesInitialized) return JNI_TRUE;

    if (simpleVramHeadroom >= 0) {
        g_aimdo.set_simple_vram_headroom(static_cast<int64_t>(simpleVramHeadroom));
    }
    g_aimdo.set_nvml_pressure(false);

    if (!g_aimdo.plat_init()) {
        return JNI_FALSE;
    }
    int dev = static_cast<int>(deviceId);
    uint64_t headroom = static_cast<uint64_t>(extraVramHeadroom < 0 ? 0 : extraVramHeadroom);
    if (g_aimdo.init(&dev, &headroom, 1)) {
        g_aimdo.devicesInitialized = true;
        return JNI_TRUE;
    }
    g_aimdo.plat_cleanup();
    return JNI_FALSE;
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeAimdo_deinit(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(g_aimdoMutex);
    if (g_aimdo.handle && g_aimdo.devicesInitialized) {
        g_aimdo.cleanup();
        g_aimdo.plat_cleanup();
        g_aimdo.devicesInitialized = false;
    }
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_getDevCtx(JNIEnv*, jclass, jint deviceId) {
    std::lock_guard<std::mutex> lock(g_aimdoMutex);
    if (!g_aimdo.handle || !g_aimdo.devicesInitialized) return 0;
    return reinterpret_cast<jlong>(g_aimdo.get_devctx(static_cast<int>(deviceId)));
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_getTotalVramUsage(JNIEnv*, jclass, jlong devCtx) {
    if (!g_aimdo.handle || devCtx == 0) return 0;
    return static_cast<jlong>(g_aimdo.get_total_vram_usage(reinterpret_cast<void*>(devCtx)));
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeAimdo_setSimpleVramHeadroom(JNIEnv*, jclass, jlong headroomBytes) {
    std::lock_guard<std::mutex> lock(g_aimdoMutex);
    if (g_aimdo.handle && g_aimdo.set_simple_vram_headroom && headroomBytes >= 0) {
        g_aimdo.set_simple_vram_headroom(static_cast<int64_t>(headroomBytes));
    }
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarAllocate(
    JNIEnv*, jclass, jlong devCtx, jlong sizeBytes, jint deviceId
) {
    if (!g_aimdo.handle || devCtx == 0) return 0;
    void* ptr = g_aimdo.vbar_allocate(
        reinterpret_cast<void*>(devCtx),
        static_cast<uint64_t>(sizeBytes),
        static_cast<int>(deviceId),
        nullptr
    );
    return reinterpret_cast<jlong>(ptr);
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarGetBaseAddr(JNIEnv*, jclass, jlong devCtx, jlong vbarPtr) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return 0;
    return static_cast<jlong>(g_aimdo.vbar_get(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr)));
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarPrioritize(JNIEnv*, jclass, jlong devCtx, jlong vbarPtr) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return;
    g_aimdo.vbar_prioritize(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr), UINT64_MAX);
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarDeprioritize(JNIEnv*, jclass, jlong devCtx, jlong vbarPtr) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return;
    g_aimdo.vbar_deprioritize(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr));
}

JNIEXPORT jint JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarFault(
    JNIEnv*, jclass, jlong devCtx, jlong vbarPtr, jlong offset, jlong sizeBytes
) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return 2;
    size_t sigLen = static_cast<size_t>(sizeBytes / (32ULL * 1024ULL * 1024ULL)) + 2;
    std::vector<uint32_t> sig(sigLen, 0);
    return g_aimdo.vbar_fault(
        reinterpret_cast<void*>(devCtx),
        reinterpret_cast<void*>(vbarPtr),
        static_cast<uint64_t>(offset),
        static_cast<uint64_t>(sizeBytes),
        sig.data()
    );
}

JNIEXPORT jboolean JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarUnpin(
    JNIEnv*, jclass, jlong devCtx, jlong vbarPtr, jlong offset, jlong sizeBytes
) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return JNI_FALSE;
    return g_aimdo.vbar_unpin(
        reinterpret_cast<void*>(devCtx),
        reinterpret_cast<void*>(vbarPtr),
        static_cast<uint64_t>(offset),
        static_cast<uint64_t>(sizeBytes)
    ) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarLoadedSize(JNIEnv*, jclass, jlong devCtx, jlong vbarPtr) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return 0;
    return static_cast<jlong>(g_aimdo.vbar_loaded_size(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr)));
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarFreeMemory(
    JNIEnv*, jclass, jlong devCtx, jlong vbarPtr, jlong sizeBytes
) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return 0;
    return static_cast<jlong>(g_aimdo.vbar_free_memory(
        reinterpret_cast<void*>(devCtx),
        reinterpret_cast<void*>(vbarPtr),
        static_cast<uint64_t>(sizeBytes)
    ));
}

JNIEXPORT void JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarFree(JNIEnv*, jclass, jlong devCtx, jlong vbarPtr) {
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0) return;
    g_aimdo.vbar_free(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr));
}

JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarsAnalyze(JNIEnv*, jclass, jlong devCtx) {
    if (!g_aimdo.handle || devCtx == 0) return 0;
    return static_cast<jlong>(g_aimdo.vbars_analyze(reinterpret_cast<void*>(devCtx), false));
}

// Zero-copy comfy-aimdo VBAR tensor staging:
// Faults VBAR pages for [offset, offset + nbytes), copies CPU tensor bytes into VBAR VRAM,
// and wraps that VBAR device address in an ATen CUDA tensor whose deleter calls vbar_unpin!
JNIEXPORT jlong JNICALL Java_ai_quirkyui_torch_NativeAimdo_vbarStageTensor(
    JNIEnv*, jclass,
    jlong devCtx, jlong vbarPtr, jlong baseAddr, jlong offset, jint deviceId, jlong srcTensorHandle
) {
#ifdef QUIRKY_HAS_CUDA
    if (!g_aimdo.handle || devCtx == 0 || vbarPtr == 0 || srcTensorHandle == 0) return 0;
    const auto& src = *reinterpret_cast<at::Tensor*>(srcTensorHandle);
    at::Tensor cpuContig = src.is_cpu() ? src.contiguous() : src.to(at::kCPU).contiguous();
    uint64_t nbytes = static_cast<uint64_t>(cpuContig.numel() * cpuContig.element_size());
    if (nbytes == 0) return 0;

    size_t sigLen = static_cast<size_t>(nbytes / (32ULL * 1024ULL * 1024ULL)) + 2;
    std::vector<uint32_t> sig(sigLen, 0);
    int res = g_aimdo.vbar_fault(
        reinterpret_cast<void*>(devCtx),
        reinterpret_cast<void*>(vbarPtr),
        static_cast<uint64_t>(offset),
        nbytes,
        sig.data()
    );
    if (res != 0) {
        return 0; // OOM or fault failure -> Kotlin falls back gracefully
    }

    void* dstPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(baseAddr) + static_cast<uintptr_t>(offset));
    cudaError_t cerr = cudaMemcpy(dstPtr, cpuContig.data_ptr(), nbytes, cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        g_aimdo.vbar_unpin(reinterpret_cast<void*>(devCtx), reinterpret_cast<void*>(vbarPtr), static_cast<uint64_t>(offset), nbytes);
        return 0;
    }

    void* ctxCopy = reinterpret_cast<void*>(devCtx);
    void* vbarCopy = reinterpret_cast<void*>(vbarPtr);
    uint64_t offCopy = static_cast<uint64_t>(offset);
    auto opts = at::TensorOptions()
        .dtype(cpuContig.scalar_type())
        .device(c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(deviceId)));

    at::Tensor gpuTensor = at::from_blob(
        dstPtr,
        cpuContig.sizes().vec(),
        [ctxCopy, vbarCopy, offCopy, nbytes](void*) {
            if (g_aimdo.handle && g_aimdo.vbar_unpin) {
                g_aimdo.vbar_unpin(ctxCopy, vbarCopy, offCopy, nbytes);
            }
        },
        opts
    );
    return reinterpret_cast<jlong>(new at::Tensor(std::move(gpuTensor)));
#else
    return 0;
#endif
}

} // extern "C"
