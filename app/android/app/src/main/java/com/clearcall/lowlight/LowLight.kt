package com.clearcall.lowlight

import android.content.Context

/** Quality levels for the Enhance button, best first. */
enum class Level(val label: String, val half: Boolean) {
  FULL("Full", half = false), //          brighten at 640x480
  HALF("Half + resize", half = true), //  brighten at 320x240, plain resize back up
}

/**
 * Shared settings and live stats for the Enhance filter. Settings are written
 * from the React Native module and read by the frame processor on the camera
 * thread.
 */
object LowLight {
  const val EFFECT_NAME = "enhance"

  /**
   * Average time per frame (ms) above which a level is too slow. 42 ms = 24
   * fps: we keep the sharper full-size picture as long as video stays at
   * least as smooth as film, rather than dropping to half size to reach 30.
   */
  const val FRAME_BUDGET_MS = 42.0

  /** Frames to average before judging a level's speed. */
  const val FRAMES_TO_JUDGE = 20

  /**
   * Strength control, from the camera frame's brightness (0 = black, 1 = white):
   * full AI effect at or below DARK, none at or above BRIGHT, a blend between.
   * The phone camera already brightens dim scenes itself, so a frame at ~0.3 is
   * only a little dark; the model would wash it out at full strength.
   */
  const val DARK = 0.15f
  const val BRIGHT = 0.40f

  lateinit var appContext: Context

  /** Upper limit on the AI effect, 0..1. */
  @Volatile var maxStrength = 1f

  /** Temporal denoising on/off. */
  @Volatile var denoise = true

  /** null = automatic (GPU, then NPU, then CPU). */
  @Volatile var preferredBackend: Backend? = null

  /** Level to start at; the processor steps down from here when too slow. */
  @Volatile var startLevel: Level = Level.FULL

  /** Bumped whenever a setting changes, so the processor rebuilds its engines. */
  @Volatile var configVersion: Int = 0

  fun configure(backend: Backend?, level: Level) {
    preferredBackend = backend
    startLevel = level
    configVersion++
  }

  /** Model input size for a camera frame of [w] x [h] at [level]. */
  fun modelSizeFor(w: Int, h: Int, level: Level): Pair<Int, Int> {
    val landscape = w >= h
    return when {
      !level.half && landscape -> 640 to 480
      !level.half -> 480 to 640
      landscape -> 320 to 240
      else -> 240 to 320
    }
  }

  // ---- live stats, updated by the processor ----
  @Volatile var level: Level? = null
  @Volatile var autoReason: String? = null // why the level was lowered, if it was
  @Volatile var activeBackend: Backend? = null
  @Volatile var modelWidth = 0
  @Volatile var modelHeight = 0
  @Volatile var frameWidth = 0
  @Volatile var frameHeight = 0
  @Volatile var avgModelMs = 0.0
  @Volatile var avgTotalMs = 0.0
  @Volatile var avgReadMs = 0.0 // camera frame -> I420 (GPU readback)
  @Volatile var avgConvMs = 0.0 // YUV <-> RGB conversion, both ways
  @Volatile var avgWaitMs = 0.0 // camera thread waiting for the AI thread
  @Volatile var brightness = 0f // latest frame, 0..1
  @Volatile var strength = 0f // AI effect applied to the latest frame, 0..1
  @Volatile var framesProcessed = 0L
  @Volatile var lastError: String? = null

  fun recordFrame(
    modelMs: Double,
    totalMs: Double,
    readMs: Double = 0.0,
    convMs: Double = 0.0,
    waitMs: Double = 0.0,
  ) {
    val a = if (framesProcessed == 0L) 1.0 else 0.1
    avgModelMs += a * (modelMs - avgModelMs)
    avgTotalMs += a * (totalMs - avgTotalMs)
    avgReadMs += a * (readMs - avgReadMs)
    avgConvMs += a * (convMs - avgConvMs)
    avgWaitMs += a * (waitMs - avgWaitMs)
    framesProcessed++
  }

  fun resetStats() {
    avgModelMs = 0.0
    avgTotalMs = 0.0
    avgReadMs = 0.0
    avgConvMs = 0.0
    avgWaitMs = 0.0
    framesProcessed = 0
    lastError = null
  }
}
