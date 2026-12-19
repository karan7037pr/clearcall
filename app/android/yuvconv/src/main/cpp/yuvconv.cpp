// Camera I420 <-> float RGB for the TFLite models (BT.601 limited range,
// which is what WebRTC uses). Writes straight into the model's input buffer
// and the output video buffer, so no Java arrays or extra copies are needed.
#include <jni.h>
#include <stdint.h>

namespace {

inline float clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
inline uint8_t toByte(float v) {
  int i = static_cast<int>(v + 0.5f);
  return static_cast<uint8_t>(i < 0 ? 0 : (i > 255 ? 255 : i));
}

void throwIAE(JNIEnv* env, const char* msg) {
  jclass c = env->FindClass("java/lang/IllegalArgumentException");
  if (c) env->ThrowNew(c, msg);
}

// Returns the buffer's address if it is direct and holds at least `need` bytes.
void* addr(JNIEnv* env, jobject buf, jlong need, const char* name) {
  if (!buf) { throwIAE(env, name); return nullptr; }
  void* p = env->GetDirectBufferAddress(buf);
  jlong cap = env->GetDirectBufferCapacity(buf);
  if (!p || cap < need) { throwIAE(env, name); return nullptr; }
  return p;
}

}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_clearcall_yuv_YuvConv_i420ToRgbF(JNIEnv* env, jclass, jobject yb, jint sy, jobject ub, jint su,
                                          jobject vb, jint sv, jint w, jint h, jobject rgbb) {
  if (w <= 0 || h <= 0) { throwIAE(env, "size"); return; }
  const int cw = (w + 1) / 2, ch = (h + 1) / 2;
  auto* Y = static_cast<const uint8_t*>(addr(env, yb, (jlong)sy * (h - 1) + w, "y"));
  if (!Y) return;
  auto* U = static_cast<const uint8_t*>(addr(env, ub, (jlong)su * (ch - 1) + cw, "u"));
  if (!U) return;
  auto* V = static_cast<const uint8_t*>(addr(env, vb, (jlong)sv * (ch - 1) + cw, "v"));
  if (!V) return;
  auto* out = static_cast<float*>(addr(env, rgbb, (jlong)w * h * 3 * 4, "rgb"));
  if (!out) return;

  const float k = 1.f / 255.f;
  for (int y = 0; y < h; ++y) {
    const uint8_t* yr = Y + (size_t)y * sy;
    const uint8_t* ur = U + (size_t)(y >> 1) * su;
    const uint8_t* vr = V + (size_t)(y >> 1) * sv;
    float* o = out + (size_t)y * w * 3;
    for (int x = 0; x < w; ++x) {
      const float c = (static_cast<float>(yr[x]) - 16.f) * 1.164f;
      const float d = static_cast<float>(ur[x >> 1]) - 128.f;
      const float e = static_cast<float>(vr[x >> 1]) - 128.f;
      o[0] = clamp01((c + 1.596f * e) * k);
      o[1] = clamp01((c - 0.392f * d - 0.813f * e) * k);
      o[2] = clamp01((c + 2.017f * d) * k);
      o += 3;
    }
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_clearcall_yuv_YuvConv_rgbFToI420(JNIEnv* env, jclass, jobject rgbb, jint w, jint h, jobject yb, jint sy,
                                          jobject ub, jint su, jobject vb, jint sv) {
  if (w <= 0 || h <= 0) { throwIAE(env, "size"); return; }
  const int cw = (w + 1) / 2, ch = (h + 1) / 2;
  auto* in = static_cast<const float*>(addr(env, rgbb, (jlong)w * h * 3 * 4, "rgb"));
  if (!in) return;
  auto* Y = static_cast<uint8_t*>(addr(env, yb, (jlong)sy * (h - 1) + w, "y"));
  if (!Y) return;
  auto* U = static_cast<uint8_t*>(addr(env, ub, (jlong)su * (ch - 1) + cw, "u"));
  if (!U) return;
  auto* V = static_cast<uint8_t*>(addr(env, vb, (jlong)sv * (ch - 1) + cw, "v"));
  if (!V) return;

  // Luma, one per pixel.
  for (int y = 0; y < h; ++y) {
    const float* p = in + (size_t)y * w * 3;
    uint8_t* yr = Y + (size_t)y * sy;
    for (int x = 0; x < w; ++x) {
      const float r = clamp01(p[0]), g = clamp01(p[1]), b = clamp01(p[2]);
      yr[x] = toByte(16.f + 65.481f * r + 128.553f * g + 24.966f * b);
      p += 3;
    }
  }
  // Chroma, from the average of each 2x2 block.
  for (int cy = 0; cy < ch; ++cy) {
    const int y0 = cy * 2, y1 = (y0 + 1 < h) ? y0 + 1 : y0;
    const float* r0 = in + (size_t)y0 * w * 3;
    const float* r1 = in + (size_t)y1 * w * 3;
    uint8_t* ur = U + (size_t)cy * su;
    uint8_t* vr = V + (size_t)cy * sv;
    for (int cx = 0; cx < cw; ++cx) {
      const int x0 = cx * 2, x1 = (x0 + 1 < w) ? x0 + 1 : x0;
      float r = 0.25f * (clamp01(r0[x0 * 3]) + clamp01(r0[x1 * 3]) + clamp01(r1[x0 * 3]) + clamp01(r1[x1 * 3]));
      float g = 0.25f * (clamp01(r0[x0 * 3 + 1]) + clamp01(r0[x1 * 3 + 1]) + clamp01(r1[x0 * 3 + 1]) +
                         clamp01(r1[x1 * 3 + 1]));
      float b = 0.25f * (clamp01(r0[x0 * 3 + 2]) + clamp01(r0[x1 * 3 + 2]) + clamp01(r1[x0 * 3 + 2]) +
                         clamp01(r1[x1 * 3 + 2]));
      ur[cx] = toByte(128.f - 37.797f * r - 74.203f * g + 112.0f * b);
      vr[cx] = toByte(128.f + 112.0f * r - 93.786f * g - 18.214f * b);
    }
  }
}

// ---------------------------------------------------------------------------
// Quality controls for the Enhance filter.
// ---------------------------------------------------------------------------

// Average brightness of a luma plane, 0..1 (samples every 4th pixel and row).
extern "C" JNIEXPORT jfloat JNICALL
Java_com_clearcall_yuv_YuvConv_meanLuma(JNIEnv* env, jclass, jobject yb, jint sy, jint w, jint h) {
  if (w <= 0 || h <= 0) { throwIAE(env, "size"); return 0.f; }
  auto* Y = static_cast<const uint8_t*>(addr(env, yb, (jlong)sy * (h - 1) + w, "y"));
  if (!Y) return 0.f;
  uint64_t sum = 0, n = 0;
  for (int y = 0; y < h; y += 4) {
    const uint8_t* r = Y + (size_t)y * sy;
    for (int x = 0; x < w; x += 4) { sum += r[x]; ++n; }
  }
  // Limited range: 16 = black, 235 = white.
  float m = (static_cast<float>(sum) / static_cast<float>(n) - 16.f) / 219.f;
  return clamp01(m);
}

namespace {

// Motion-adaptive temporal filter: where a pixel barely changed since the
// last frame (sensor noise) move only part of the way to the new value; where
// it changed a lot (real motion) take the new value, so nothing smears.
inline uint8_t temporal(uint8_t cur, uint8_t prev, float threshold, float kMin) {
  const float d = static_cast<float>(cur) - static_cast<float>(prev);
  const float ad = d < 0 ? -d : d;
  float k = kMin + (1.f - kMin) * (ad / threshold);
  if (k > 1.f) k = 1.f;
  return toByte(static_cast<float>(prev) + k * d);
}

}  // namespace

// Model output blended with the model input by `strength` (0 = original,
// 1 = full AI), converted to I420 and (optionally) temporally denoised.
//   denoise: 0 = off, 1 = filter against prev planes, 2 = reset prev planes.
// prev planes are tightly packed (stride = width, chroma stride = (width+1)/2).
extern "C" JNIEXPORT void JNICALL
Java_com_clearcall_yuv_YuvConv_blendToI420(JNIEnv* env, jclass, jobject outb, jobject inb, jfloat strength,
                                           jint w, jint h, jobject yb, jint sy, jobject ub, jint su, jobject vb,
                                           jint sv, jobject pyb, jobject pub, jobject pvb, jint denoise) {
  if (w <= 0 || h <= 0) { throwIAE(env, "size"); return; }
  const int cw = (w + 1) / 2, ch = (h + 1) / 2;
  const jlong rgbBytes = (jlong)w * h * 3 * 4;
  auto* O = static_cast<const float*>(addr(env, outb, rgbBytes, "model out"));
  if (!O) return;
  auto* I = static_cast<const float*>(addr(env, inb, rgbBytes, "model in"));
  if (!I) return;
  auto* Y = static_cast<uint8_t*>(addr(env, yb, (jlong)sy * (h - 1) + w, "y"));
  if (!Y) return;
  auto* U = static_cast<uint8_t*>(addr(env, ub, (jlong)su * (ch - 1) + cw, "u"));
  if (!U) return;
  auto* V = static_cast<uint8_t*>(addr(env, vb, (jlong)sv * (ch - 1) + cw, "v"));
  if (!V) return;
  uint8_t *PY = nullptr, *PU = nullptr, *PV = nullptr;
  if (denoise) {
    PY = static_cast<uint8_t*>(addr(env, pyb, (jlong)w * h, "prev y"));
    if (!PY) return;
    PU = static_cast<uint8_t*>(addr(env, pub, (jlong)cw * ch, "prev u"));
    if (!PU) return;
    PV = static_cast<uint8_t*>(addr(env, pvb, (jlong)cw * ch, "prev v"));
    if (!PV) return;
  }
  const float s = strength < 0.f ? 0.f : (strength > 1.f ? 1.f : strength);
  auto px = [&](size_t i) { return clamp01(I[i] + s * (clamp01(O[i]) - I[i])); };

  // Luma.
  for (int y = 0; y < h; ++y) {
    uint8_t* yr = Y + (size_t)y * sy;
    for (int x = 0; x < w; ++x) {
      const size_t i = ((size_t)y * w + x) * 3;
      uint8_t v = toByte(16.f + 65.481f * px(i) + 128.553f * px(i + 1) + 24.966f * px(i + 2));
      if (denoise == 1) v = temporal(v, PY[(size_t)y * w + x], 20.f, 0.35f);
      yr[x] = v;
      if (denoise) PY[(size_t)y * w + x] = v;
    }
  }
  // Chroma (2x2 average).
  for (int cy = 0; cy < ch; ++cy) {
    const int y0 = cy * 2, y1 = (y0 + 1 < h) ? y0 + 1 : y0;
    uint8_t* ur = U + (size_t)cy * su;
    uint8_t* vr = V + (size_t)cy * sv;
    for (int cx = 0; cx < cw; ++cx) {
      const int x0 = cx * 2, x1 = (x0 + 1 < w) ? x0 + 1 : x0;
      const size_t a = ((size_t)y0 * w + x0) * 3, b = ((size_t)y0 * w + x1) * 3;
      const size_t c = ((size_t)y1 * w + x0) * 3, d = ((size_t)y1 * w + x1) * 3;
      const float r = 0.25f * (px(a) + px(b) + px(c) + px(d));
      const float g = 0.25f * (px(a + 1) + px(b + 1) + px(c + 1) + px(d + 1));
      const float bl = 0.25f * (px(a + 2) + px(b + 2) + px(c + 2) + px(d + 2));
      uint8_t u = toByte(128.f - 37.797f * r - 74.203f * g + 112.0f * bl);
      uint8_t v = toByte(128.f + 112.0f * r - 93.786f * g - 18.214f * bl);
      const size_t pi = (size_t)cy * cw + cx;
      if (denoise == 1) {
        u = temporal(u, PU[pi], 12.f, 0.35f);
        v = temporal(v, PV[pi], 12.f, 0.35f);
      }
      ur[cx] = u;
      vr[cx] = v;
      if (denoise) { PU[pi] = u; PV[pi] = v; }
    }
  }
}
