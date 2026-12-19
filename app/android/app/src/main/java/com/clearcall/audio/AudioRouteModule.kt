package com.clearcall.audio

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod

/**
 * Where call audio plays: loudspeaker (hands-free, the default for video calls)
 * or the earpiece. If headphones / a Bluetooth headset are connected, they win.
 * WebRTC plays call audio as "voice communication", which Android sends to the
 * earpiece unless told otherwise.
 */
class AudioRouteModule(ctx: ReactApplicationContext) : ReactContextBaseJavaModule(ctx) {
  override fun getName() = "AudioRoute"

  private val am get() = reactApplicationContext.getSystemService(Context.AUDIO_SERVICE) as AudioManager

  private val headsetTypes = setOf(
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
    AudioDeviceInfo.TYPE_USB_HEADSET,
    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
  ) + (if (Build.VERSION.SDK_INT >= 31) setOf(AudioDeviceInfo.TYPE_BLE_HEADSET) else emptySet())

  /** speaker=true: loudspeaker; false: earpiece. Resolves the route actually used. */
  @ReactMethod
  fun setSpeaker(speaker: Boolean, promise: Promise) {
    try {
      val am = am
      am.mode = AudioManager.MODE_IN_COMMUNICATION
      if (Build.VERSION.SDK_INT >= 31) {
        val devices = am.availableCommunicationDevices
        val headset = devices.firstOrNull { it.type in headsetTypes }
        val want = headset ?: devices.firstOrNull {
          it.type == if (speaker) AudioDeviceInfo.TYPE_BUILTIN_SPEAKER else AudioDeviceInfo.TYPE_BUILTIN_EARPIECE
        }
        if (want != null) am.setCommunicationDevice(want) else am.clearCommunicationDevice()
        promise.resolve(routeName(am.communicationDevice?.type))
      } else {
        val headset = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).any { it.type in headsetTypes }
        @Suppress("DEPRECATION")
        am.isSpeakerphoneOn = speaker && !headset
        @Suppress("DEPRECATION")
        promise.resolve(if (headset) "headset" else if (am.isSpeakerphoneOn) "speaker" else "earpiece")
      }
    } catch (e: Exception) {
      promise.reject("route", e)
    }
  }

  /** Call ended: give audio routing back to the system. */
  @ReactMethod
  fun reset() {
    try {
      val am = am
      if (Build.VERSION.SDK_INT >= 31) {
        am.clearCommunicationDevice()
      } else {
        @Suppress("DEPRECATION")
        am.isSpeakerphoneOn = false
      }
      am.mode = AudioManager.MODE_NORMAL
    } catch (_: Exception) {
    }
  }

  private fun routeName(type: Int?) = when (type) {
    AudioDeviceInfo.TYPE_BUILTIN_SPEAKER -> "speaker"
    AudioDeviceInfo.TYPE_BUILTIN_EARPIECE -> "earpiece"
    null -> "default"
    else -> if (type in headsetTypes) "headset" else "other"
  }
}
