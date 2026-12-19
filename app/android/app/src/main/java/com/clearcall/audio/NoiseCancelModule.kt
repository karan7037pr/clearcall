package com.clearcall.audio

import com.clearcall.denoise.NoiseCancel
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod

/** JS side: NativeModules.NoiseCancel (see src/noisecancel.ts). */
class NoiseCancelModule(private val ctx: ReactApplicationContext) : ReactContextBaseJavaModule(ctx) {
  override fun getName() = "NoiseCancel"

  override fun getConstants(): Map<String, Any> = mapOf("available" to NoiseCancel.isAvailable())

  @ReactMethod
  fun setEnabled(on: Boolean, promise: Promise) {
    NoiseCancel.setEnabled(ctx, on)
    promise.resolve(NoiseCancel.status)
  }

  /** Noise reduction strength in dB: 100 = full, ~15 = gentle. */
  @ReactMethod
  fun setStrength(db: Double) {
    NoiseCancel.setAttenuation(db.toFloat())
  }

  @ReactMethod
  fun getStats(promise: Promise) {
    val m = Arguments.createMap()
    m.putBoolean("available", NoiseCancel.isAvailable())
    m.putBoolean("enabled", NoiseCancel.isEnabled())
    m.putString("status", NoiseCancel.status)
    m.putInt("sampleRate", NoiseCancel.sampleRate)
    m.putInt("channels", NoiseCancel.channels)
    m.putDouble("frames", NoiseCancel.frames.toDouble())
    m.putDouble("avgMs", NoiseCancel.avgMs)
    m.putDouble("maxMs", NoiseCancel.maxMs)
    m.putDouble("snrDb", NoiseCancel.lsnr.toDouble())
    m.putDouble("strengthDb", NoiseCancel.attenDb.toDouble())
    NoiseCancel.lastError?.let { m.putString("error", it) }
    promise.resolve(m)
  }
}
