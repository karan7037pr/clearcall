// JNI glue between the microphone hook and DeepFilterNet's C API (libdf.so).
// libdf is opened with dlopen so this library builds for every ABI even where
// libdf.so isn't shipped; available() then returns false.
#include <jni.h>
#include <dlfcn.h>
#include <android/log.h>
#include <cstdint>
#include <cstring>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Denoise", __VA_ARGS__)

namespace {
struct DFState;
using CreateFn = DFState *(*)(const char *, float);
using FrameLenFn = size_t (*)(DFState *);
using ProcessFn = float (*)(DFState *, float *, float *);
using AttenFn = void (*)(DFState *, float);
using FreeFn = void (*)(DFState *);

void *g_lib = nullptr;
CreateFn df_create = nullptr;
FrameLenFn df_get_frame_length = nullptr;
ProcessFn df_process_frame = nullptr;
AttenFn df_set_atten_lim = nullptr;
FreeFn df_free = nullptr;

bool load() {
    if (g_lib) return true;
    void *h = dlopen("libdf.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        LOG("libdf.so not available: %s", dlerror());
        return false;
    }
    df_create = (CreateFn)dlsym(h, "df_create");
    df_get_frame_length = (FrameLenFn)dlsym(h, "df_get_frame_length");
    df_process_frame = (ProcessFn)dlsym(h, "df_process_frame");
    df_set_atten_lim = (AttenFn)dlsym(h, "df_set_atten_lim");
    df_free = (FreeFn)dlsym(h, "df_free");
    if (!df_create || !df_get_frame_length || !df_process_frame || !df_set_atten_lim || !df_free) {
        LOG("libdf.so is missing symbols");
        dlclose(h);
        return false;
    }
    g_lib = h;
    return true;
}

struct Handle {
    DFState *st;
    int hop;  // samples per DeepFilterNet frame (480 = 10 ms at 48 kHz)
    float in[1024];
    float out[1024];
};
}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL Java_com_clearcall_denoise_DenoiseNative_available(JNIEnv *, jclass) {
    return load();
}

JNIEXPORT jlong JNICALL Java_com_clearcall_denoise_DenoiseNative_create(JNIEnv *env, jclass, jstring modelPath,
                                                                       jfloat attenDb) {
    if (!load()) return 0;
    const char *p = env->GetStringUTFChars(modelPath, nullptr);
    DFState *st = df_create(p, attenDb);
    env->ReleaseStringUTFChars(modelPath, p);
    if (!st) return 0;
    int hop = (int)df_get_frame_length(st);
    if (hop <= 0 || hop > 1024) {
        df_free(st);
        return 0;
    }
    auto *h = new Handle();
    h->st = st;
    h->hop = hop;
    LOG("DeepFilterNet ready, frame %d samples", hop);
    return (jlong)(intptr_t)h;
}

JNIEXPORT jint JNICALL Java_com_clearcall_denoise_DenoiseNative_frameLength(JNIEnv *, jclass, jlong handle) {
    return handle ? ((Handle *)(intptr_t)handle)->hop : 0;
}

JNIEXPORT void JNICALL Java_com_clearcall_denoise_DenoiseNative_setAtten(JNIEnv *, jclass, jlong handle, jfloat db) {
    if (handle) df_set_atten_lim(((Handle *)(intptr_t)handle)->st, db);
}

// Cleans `samples` mono 16-bit samples in place in a direct ByteBuffer.
// `samples` must be a multiple of the frame length. Returns the last frame's
// local SNR (dB), or -999 on bad input.
JNIEXPORT jfloat JNICALL Java_com_clearcall_denoise_DenoiseNative_processPcm16(JNIEnv *env, jclass, jlong handle,
                                                                             jobject buf, jint samples) {
    if (!handle) return -999.f;
    auto *h = (Handle *)(intptr_t)handle;
    auto *pcm = (int16_t *)env->GetDirectBufferAddress(buf);
    jlong cap = env->GetDirectBufferCapacity(buf);
    if (!pcm || samples <= 0 || samples % h->hop != 0 || cap < (jlong)samples * 2) return -999.f;
    float lsnr = 0.f;
    for (int off = 0; off < samples; off += h->hop) {
        int16_t *s = pcm + off;
        for (int i = 0; i < h->hop; i++) h->in[i] = s[i] * (1.0f / 32768.0f);
        lsnr = df_process_frame(h->st, h->in, h->out);
        for (int i = 0; i < h->hop; i++) {
            float v = h->out[i] * 32768.0f;
            s[i] = (int16_t)(v > 32767.f ? 32767.f : (v < -32768.f ? -32768.f : v));
        }
    }
    return lsnr;
}

JNIEXPORT void JNICALL Java_com_clearcall_denoise_DenoiseNative_free(JNIEnv *, jclass, jlong handle) {
    if (!handle) return;
    auto *h = (Handle *)(intptr_t)handle;
    df_free(h->st);
    delete h;
}
}
