package com.clearcall.lowlight

import android.util.Log
import com.clearcall.yuv.YuvConv
import com.oney.WebRTCModule.videoEffects.VideoFrameProcessor
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import org.webrtc.JavaI420Buffer
import org.webrtc.SurfaceTextureHelper
import org.webrtc.VideoFrame

/**
 * The Enhance filter: improves camera frames with on-device AI before WebRTC
 * encodes them.
 *
 * Pipelined: the AI model runs on its own thread. While it works on frame N,
 * the camera thread prepares frame N and finishes frame N-1, so a frame comes
 * out every max(AI time, preparation time) instead of their sum. Each frame
 * leaves one frame later (~35 ms).
 *
 *   camera thread:  [read+convert N]─wait N-1─[submit N][finish N-1]→ encoder
 *   AI thread:                                [ model N ...........]
 *
 * Quality:
 *  - Strength: full effect in the dark, fading out as the room gets brighter,
 *    so faces aren't washed out.
 *  - Temporal denoise: averages away sensor noise (which the brightening
 *    amplifies) where nothing moved, keeps moving parts sharp.
 *
 * Levels (see [Level]): starts at FULL (640x480); steps down to HALF (320x240,
 * plain resize back up) if the phone still can't keep up.
 */
class LowLightProcessor : VideoFrameProcessor {
  private val worker: ExecutorService = Executors.newSingleThreadExecutor { r ->
    Thread(r, "EnhanceAI").apply { priority = Thread.NORM_PRIORITY + 2 }
  }

  /** Created, used and closed on the worker thread (GPU delegate rule). */
  private var engine: LowLightEngine? = null
  private var level = LowLight.startLevel
  private var engineVersion = -1
  private var failedKey: Pair<Int, Level>? = null

  // Double buffers: slot i = (model input, model output).
  private val inBufs = arrayOfNulls<ByteBuffer>(2)
  private val outBufs = arrayOfNulls<ByteBuffer>(2)
  private var slot = 0

  /** Frame currently on the AI thread. */
  private class Job(
    val slot: Int, val mw: Int, val mh: Int, val fw: Int, val fh: Int,
    val rotation: Int, val timestampNs: Long, val brightness: Float,
    val future: Future<Double>,
  )

  private var pending: Job? = null

  // Strength and denoise state.
  private var strength = -1f
  private var prevY: ByteBuffer? = null
  private var prevU: ByteBuffer? = null
  private var prevV: ByteBuffer? = null
  private var prevW = 0
  private var prevH = 0

  // Speed judging and stats.
  private var framesAtLevel = 0
  private var slowSum = 0.0
  private var warmFrames = 0
  private var avgResizeMs = 0.0
  private var avgWaitMs = 0.0

  override fun process(frame: VideoFrame, textureHelper: SurfaceTextureHelper): VideoFrame? {
    val t0 = System.nanoTime()
    val src = frame.buffer
    val fw = src.width
    val fh = src.height
    val (mw, mh) = LowLight.modelSizeFor(fw, fh, level)

    if (!enginesFor(mw, mh)) return null // null = send the original frame
    val eng = engine!!

    // 1. Scale (on the GPU for camera textures) and read back as I420.
    val scaled = src.cropAndScale(0, 0, fw, fh, mw, mh)
    val i420 = scaled.toI420()
    scaled.release()
    if (i420 == null) return null
    val t1 = System.nanoTime()

    // 2. YUV -> float RGB into this slot's model input; measure brightness.
    val s = slot
    val brightness: Float
    try {
      YuvConv.i420ToRgbF(
        i420.dataY, i420.strideY, i420.dataU, i420.strideU, i420.dataV, i420.strideV,
        mw, mh, inBufs[s],
      )
      brightness = YuvConv.meanLuma(i420.dataY, i420.strideY, mw, mh)
    } catch (t: Throwable) {
      return fail("Preparing the frame failed", t)
    } finally {
      i420.release()
    }
    val t2 = System.nanoTime()

    // 3. Wait for the previous frame's AI result.
    val prev = pending
    var prevModelMs = 0.0
    if (prev != null) {
      try {
        prevModelMs = prev.future.get()
      } catch (t: Throwable) {
        pending = null
        return fail("AI model failed", t)
      }
    }
    val t3 = System.nanoTime()

    // 4. Hand this frame to the AI thread.
    val inBuf = inBufs[s]!!
    val outBuf = outBufs[s]!!
    pending = Job(
      s, mw, mh, fw, fh, frame.rotation, frame.timestampNs, brightness,
      worker.submit(Callable { eng.run(inBuf, outBuf) }),
    )
    slot = 1 - s

    // The very first frame has nothing finished yet: send the original.
    if (prev == null) return null

    // 5. Finish the previous frame: blend by strength, convert, denoise.
    val k = strengthFor(prev.brightness)
    val outI420: JavaI420Buffer
    try {
      outI420 = JavaI420Buffer.allocate(prev.mw, prev.mh)
      val denoise = if (!LowLight.denoise) 0 else if (ensurePrev(prev.mw, prev.mh)) 1 else 2
      YuvConv.blendToI420(
        outBufs[prev.slot], inBufs[prev.slot], k, prev.mw, prev.mh,
        outI420.dataY, outI420.strideY, outI420.dataU, outI420.strideU, outI420.dataV, outI420.strideV,
        prevY, prevU, prevV, denoise,
      )
    } catch (t: Throwable) {
      return fail("Finishing the frame failed", t)
    }
    val t4 = System.nanoTime()

    // 6. Plain resize back to the camera size when needed (HALF level).
    val result: VideoFrame.Buffer =
      if (prev.mw == prev.fw && prev.mh == prev.fh) {
        outI420
      } else {
        val resized = outI420.cropAndScale(0, 0, prev.mw, prev.mh, prev.fw, prev.fh)
        outI420.release()
        resized
      }
    val t5 = System.nanoTime()

    val totalMs = (t5 - t0) / 1e6
    LowLight.frameWidth = fw
    LowLight.frameHeight = fh
    LowLight.brightness = prev.brightness
    LowLight.strength = k
    // Leave GPU warm-up frames out of the averages.
    if (++warmFrames > WARMUP_FRAMES) {
      LowLight.recordFrame(
        prevModelMs, totalMs, (t1 - t0) / 1e6, ((t2 - t1) + (t4 - t3)) / 1e6, (t3 - t2) / 1e6,
      )
      avgResizeMs += 0.1 * ((t5 - t4) / 1e6 - avgResizeMs)
      avgWaitMs = LowLight.avgWaitMs
    }
    if (LowLight.framesProcessed > 0 && LowLight.framesProcessed % 90 == 0L) logBreakdown(mw, mh)
    judgeSpeed(totalMs, mw, mh)
    return VideoFrame(result, prev.rotation, prev.timestampNs)
  }

  /**
   * How much of the AI result to use, from the frame's brightness:
   * full in the dark, none in a well-lit room, smoothed so it doesn't pump.
   */
  private fun strengthFor(brightness: Float): Float {
    val target = ((LowLight.BRIGHT - brightness) / (LowLight.BRIGHT - LowLight.DARK)).coerceIn(0f, 1f)
    strength = if (strength < 0f) target else strength + 0.08f * (target - strength)
    return strength * LowLight.maxStrength
  }

  /** Allocates the previous-frame planes for denoising. Returns false if they were just (re)made. */
  private fun ensurePrev(w: Int, h: Int): Boolean {
    if (prevY != null && prevW == w && prevH == h) return true
    val cw = (w + 1) / 2
    val ch = (h + 1) / 2
    prevY = ByteBuffer.allocateDirect(w * h).order(ByteOrder.nativeOrder())
    prevU = ByteBuffer.allocateDirect(cw * ch).order(ByteOrder.nativeOrder())
    prevV = ByteBuffer.allocateDirect(cw * ch).order(ByteOrder.nativeOrder())
    prevW = w
    prevH = h
    return false
  }

  private fun fail(what: String, t: Throwable): VideoFrame? {
    Log.e(TAG, what, t)
    LowLight.lastError = t.message ?: t.javaClass.simpleName
    return null
  }

  /** Steps down a level when the average frame time is over budget. */
  private fun judgeSpeed(totalMs: Double, mw: Int, mh: Int) {
    framesAtLevel++
    if (framesAtLevel <= WARMUP_FRAMES) return
    slowSum += totalMs
    val judged = framesAtLevel - WARMUP_FRAMES
    if (judged < LowLight.FRAMES_TO_JUDGE) return
    val avg = slowSum / judged
    logBreakdown(mw, mh)
    framesAtLevel = 0
    slowSum = 0.0
    val next = Level.values().getOrNull(level.ordinal + 1)
    if (avg > LowLight.FRAME_BUDGET_MS && next != null) {
      val reason = "${level.label} took ${"%.0f".format(avg)} ms/frame, over ${LowLight.FRAME_BUDGET_MS.toInt()} ms"
      Log.i(TAG, "Too slow, stepping down to ${next.label}: $reason")
      LowLight.autoReason = reason
      level = next
    } else {
      // Fast enough (or already lowest): keep this level and stop judging.
      framesAtLevel = Int.MIN_VALUE / 2
    }
  }

  private fun logBreakdown(mw: Int, mh: Int) {
    Log.i(
      TAG,
      ("${level.label} ${mw}x$mh: frame %.1f ms = read %.1f + convert %.1f + wait-for-AI %.1f + resize %.1f" +
        " | AI %.1f ms (own thread) | brightness %.2f strength %.0f%%").format(
        LowLight.avgTotalMs, LowLight.avgReadMs, LowLight.avgConvMs, avgWaitMs, avgResizeMs,
        LowLight.avgModelMs, LowLight.brightness, LowLight.strength * 100,
      ),
    )
  }

  /** Waits for the frame on the AI thread and throws its result away. */
  private fun dropPending() {
    val p = pending ?: return
    pending = null
    try {
      p.future.get()
    } catch (_: Throwable) {
    }
  }

  private fun closeEngine() {
    dropPending()
    val e = engine ?: return
    engine = null
    try {
      worker.submit { e.close() }.get()
    } catch (t: Throwable) {
      Log.w(TAG, "Closing the model failed", t)
    }
  }

  override fun release() {
    closeEngine()
    worker.shutdown()
    LowLight.activeBackend = null
    LowLight.level = null
  }

  /** Makes sure the engine matches the size and level, rebuilding it (on the AI thread) when needed. */
  private fun enginesFor(w: Int, h: Int): Boolean {
    val version = LowLight.configVersion
    if (version != engineVersion) {
      // New settings: start again from the configured level.
      level = LowLight.startLevel
      LowLight.autoReason = null
      failedKey = null
    }
    val e = engine
    if (e != null && engineVersion == version && e.width == w && e.height == h) return true
    if (failedKey == version to level) return false

    closeEngine()
    return try {
      val backend = LowLight.preferredBackend
      val created = worker.submit(
        Callable { LowLightEngine.createBest(LowLight.appContext, backend, w, h) },
      ).get()
      engine = created
      inBufs[0] = created.inputBuffer
      inBufs[1] = created.newInputBuffer()
      outBufs[0] = created.outputBuffer
      outBufs[1] = created.newOutputBuffer()
      slot = 0
      engineVersion = version
      framesAtLevel = 0
      slowSum = 0.0
      warmFrames = 0
      avgResizeMs = 0.0
      avgWaitMs = 0.0
      strength = -1f
      prevY = null // re-seed the denoiser
      LowLight.level = level
      LowLight.activeBackend = created.backend
      LowLight.modelWidth = w
      LowLight.modelHeight = h
      LowLight.resetStats()
      Log.i(TAG, "Ready (${level.label}): low-light on ${created.backend.label} at ${w}x$h, pipelined")
      true
    } catch (t: Throwable) {
      Log.e(TAG, "Could not start the AI model at ${level.label}", t)
      LowLight.lastError = t.message
      val next = Level.values().getOrNull(level.ordinal + 1)
      if (next != null) {
        level = next // try a cheaper level on the next frame
        engineVersion = version
      } else {
        failedKey = version to level
      }
      false
    }
  }

  companion object {
    private const val TAG = "LowLightProcessor"
    private const val WARMUP_FRAMES = 5
  }
}
