package com.clearcall.captions

import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.modules.core.DeviceEventManagerModule

/** JS side: NativeModules.Captions + the "ClearCallCaption" event (see src/captions.ts). */
class CaptionsModule(private val ctx: ReactApplicationContext) : ReactContextBaseJavaModule(ctx) {
  override fun getName() = "Captions"

  init {
    Captions.onText = { text, final ->
      if (ctx.hasActiveReactInstance()) {
        val m = Arguments.createMap()
        m.putString("text", text)
        m.putBoolean("final", final)
        ctx.getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java).emit(EVENT, m)
      }
    }
  }

  @ReactMethod
  fun start(serverUrl: String) = Captions.start(ctx, serverUrl)

  @ReactMethod
  fun stop() = Captions.stop()

  @ReactMethod
  fun setPaused(paused: Boolean) {
    Captions.paused = paused
  }

  @ReactMethod
  fun getStats(promise: Promise) {
    val m = Arguments.createMap()
    m.putString("status", Captions.status)
    m.putDouble("loadMs", Captions.loadMs)
    m.putDouble("cpuShare", Captions.cpuShare)
    m.putDouble("lastDecodeMs", Captions.lastDecodeMs)
    m.putDouble("lastPhraseS", Captions.lastPhraseS)
    m.putDouble("dropped", Captions.dropped.toDouble())
    m.putDouble("sentences", Captions.sentences.toDouble())
    Captions.lastError?.let { m.putString("error", it) }
    promise.resolve(m)
  }

  // Required by NativeEventEmitter on the JS side.
  @ReactMethod fun addListener(eventName: String) {}

  @ReactMethod fun removeListeners(count: Double) {}

  companion object {
    const val EVENT = "ClearCallCaption"
  }
}
