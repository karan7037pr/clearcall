package com.clearcall.lowlight

import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableMap
import kotlin.concurrent.thread

/**
 * React Native bridge for the low-light filter.
 *
 * Turning the filter on/off is done from JS with
 * videoTrack._setVideoEffects(['lowlight']) / ([]); this module adds
 * settings, live stats and an on-device speed test.
 */
class LowLightModule(private val ctx: ReactApplicationContext) : ReactContextBaseJavaModule(ctx) {

  override fun getName() = "LowLight"

  /** options: { backend: 'auto' | 'gpu' | 'npu' | 'cpu', level: 'full' | 'half' } */
  @ReactMethod
  fun configure(options: ReadableMap) {
    val backend = when (if (options.hasKey("backend")) options.getString("backend") else "auto") {
      "gpu" -> Backend.GPU
      "npu" -> Backend.NPU
      "cpu" -> Backend.CPU
      else -> null
    }
    val level = when (if (options.hasKey("level")) options.getString("level") else "full") {
      "half" -> Level.HALF
      else -> Level.FULL
    }
    LowLight.configure(backend, level)
  }

  @ReactMethod
  fun getStats(promise: Promise) {
    val m = Arguments.createMap()
    m.putString("backend", LowLight.activeBackend?.label)
    m.putString("level", LowLight.level?.label)
    m.putString("autoReason", LowLight.autoReason)
    m.putInt("modelWidth", LowLight.modelWidth)
    m.putInt("modelHeight", LowLight.modelHeight)
    m.putInt("frameWidth", LowLight.frameWidth)
    m.putInt("frameHeight", LowLight.frameHeight)
    m.putDouble("modelMs", LowLight.avgModelMs)
    m.putDouble("totalMs", LowLight.avgTotalMs)
    m.putDouble("readMs", LowLight.avgReadMs)
    m.putDouble("convertMs", LowLight.avgConvMs)
    m.putDouble("waitMs", LowLight.avgWaitMs)
    m.putDouble("brightness", LowLight.brightness.toDouble())
    m.putDouble("strength", LowLight.strength.toDouble())
    m.putBoolean("denoise", LowLight.denoise)
    m.putDouble("frames", LowLight.framesProcessed.toDouble())
    m.putString("error", LowLight.lastError)
    promise.resolve(m)
  }

  /**
   * Times the model on every backend and size, on this phone.
   * Resolves with [{ backend, width, height, ok, medianMs, minMs, error }].
   */
  @ReactMethod
  fun benchmark(promise: Promise) {
    thread(name = "LowLightBenchmark") {
      val results = Arguments.createArray()
      for ((w, h) in listOf(640 to 480, 320 to 240)) {
        for (backend in Backend.values()) {
          val r = Arguments.createMap()
          r.putString("backend", backend.label)
          r.putInt("width", w)
          r.putInt("height", h)
          try {
            LowLightEngine.create(ctx, backend, w, h).use { eng ->
              repeat(5) { eng.run() }
              val times = DoubleArray(30) { eng.run() }.sorted()
              r.putBoolean("ok", true)
              r.putDouble("medianMs", times[times.size / 2])
              r.putDouble("minMs", times.first())
            }
          } catch (t: Throwable) {
            r.putBoolean("ok", false)
            r.putString("error", t.message ?: t.javaClass.simpleName)
          }
          results.pushMap(r)
        }
      }
      promise.resolve(results)
    }
  }
}
