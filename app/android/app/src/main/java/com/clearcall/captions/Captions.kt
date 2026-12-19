package com.clearcall.captions

import android.content.Context
import android.util.Log
import com.clearcall.denoise.MicHook
import com.clearcall.denoise.MicListener
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/**
 * Live captions of OUR voice, fully on this phone:
 *   mic (after noise cancel) -> 16 kHz -> Silero VAD finds each phrase
 *   -> NVIDIA FastConformer English (CC BY 4.0, int8; punctuation + capitals)
 *   transcribes it. Chosen by accuracy on Indian-accented English (ml/audio/asr_indian.py).
 * While you're still talking the growing phrase is re-transcribed about once a
 * second (partial text); when you pause, the phrase is transcribed once more
 * and sent as final. The text goes to the other person over the call's data
 * channel (JS side).
 */
object Captions : MicListener {
  private const val TAG = "Captions"
  private const val VAD_MODEL = "vad/silero_vad.onnx" // small, ships inside the app
  private const val SR = 16000
  private const val VAD_WINDOW = 512 // Silero needs 512-sample windows at 16 kHz
  private const val PARTIAL_EVERY_S = 1.0
  private const val PREROLL_S = 0.3 // keep a little audio from before speech was detected

  /** (text, final): partial text while speaking, final=true when the phrase ends. */
  @Volatile var onText: ((String, Boolean) -> Unit)? = null

  @Volatile var paused = false // mic muted: nothing is transcribed
  @Volatile var status = "off"
  @Volatile var lastError: String? = null
  @Volatile var loadMs = 0.0
  @Volatile var lastDecodeMs = 0.0 // time to transcribe the last phrase
  @Volatile var lastPhraseS = 0.0 // its length
  @Volatile var cpuShare = 0.0 // fraction of one core spent on captions (smoothed)
  @Volatile var dropped = 0L
  @Volatile var sentences = 0L

  private val queue = LinkedBlockingQueue<FloatArray>(300) // ~3 s at 10 ms blocks
  @Volatile private var running = false
  @Volatile private var inRate = 48000
  private var worker: Thread? = null

  /** Debug builds: keep the last phrases the captioner heard (cache/captions_debug) to check audio quality. */
  @Volatile var debugDir: java.io.File? = null
  private var debugCount = 0

  @Volatile private var serverUrl = ""

  /** [server]: the ClearCall server, used to download the model the first time. */
  @Synchronized
  fun start(context: Context, server: String) {
    if (running) return
    running = true
    serverUrl = server
    status = "loading model"
    lastError = null
    val app = context.applicationContext
    if (com.clearcall.BuildConfig.DEBUG) debugDir = java.io.File(app.cacheDir, "captions_debug").apply { mkdirs() }
    worker = Thread({ loop(app) }, "Captions").also { it.start() }
  }

  @Synchronized
  fun stop() {
    running = false
    if (MicHook.listener === this) MicHook.listener = null
    worker?.interrupt()
    worker = null
    queue.clear()
    status = "off"
  }

  // Audio thread: copy the 10 ms block and return.
  override fun onMicAudio(pcm16: ByteBuffer, bytes: Int, sampleRate: Int, channels: Int) {
    if (paused || channels != 1) return
    inRate = sampleRate
    val n = bytes / 2
    val le = pcm16.duplicate().order(ByteOrder.LITTLE_ENDIAN)
    val f = FloatArray(n)
    for (i in 0 until n) f[i] = le.getShort(i * 2) / 32768f
    if (!queue.offer(f)) dropped++
  }

  private fun loop(ctx: Context) {
    var rec: OfflineRecognizer? = null
    var vad: Vad? = null
    try {
      if (!ModelStore.isReady(ctx)) {
        status = "downloading model 0%"
        try {
          ModelStore.ensure(ctx, serverUrl, { f -> status = "downloading model ${(f * 100).toInt()}%" }, { running })
        } catch (e: InterruptedException) {
          throw e
        } catch (e: Exception) {
          lastError = e.message
          status = "download failed"
          Log.e(TAG, "model download failed", e)
          return
        }
        if (!running) return
      }
      status = "loading model"
      val t0 = System.nanoTime()
      rec = OfflineRecognizer(
        null, // model files come from app storage, not the APK
        OfflineRecognizerConfig(
          modelConfig = OfflineModelConfig(
            transducer = OfflineTransducerModelConfig(
              encoder = ModelStore.path(ctx, "encoder.int8.onnx"),
              decoder = ModelStore.path(ctx, "decoder.int8.onnx"),
              joiner = ModelStore.path(ctx, "joiner.int8.onnx"),
            ),
            tokens = ModelStore.path(ctx, "tokens.txt"),
            modelType = "nemo_transducer",
            numThreads = 2, // two of the big cores: keeps each update well under a second
          ),
        ),
      )
      vad = Vad(
        ctx.assets,
        VadModelConfig(
          sileroVadModelConfig = SileroVadModelConfig(
            model = VAD_MODEL,
            threshold = 0.5f,
            minSilenceDuration = 0.5f, // a half-second pause ends the phrase
            minSpeechDuration = 0.25f,
            windowSize = VAD_WINDOW,
            maxSpeechDuration = 12f, // split very long phrases
          ),
          sampleRate = SR,
          numThreads = 1,
        ),
      )
      loadMs = (System.nanoTime() - t0) / 1e6
      Log.i(TAG, "FastConformer + VAD loaded in %.0f ms".format(loadMs))

      queue.clear()
      dropped = 0
      sentences = 0
      cpuShare = 0.0
      MicHook.listener = this
      status = "on"

      val down = Downsampler()
      val pending = FloatBuf(SR) // 16 kHz samples not yet given to the VAD
      val phrase = FloatBuf(SR * 14) // current phrase (for partial text)
      val preroll = FloatBuf(SR) // last ~0.3 s before speech starts
      var speaking = false
      var sinceLastPartial = 0
      var lastPartial = ""
      var busyNs = 0L
      var wallStart = System.nanoTime()
      var wasPaused = false

      fun transcribe(samples: FloatArray, n: Int): String {
        val t = System.nanoTime()
        val s = rec.createStream()
        s.acceptWaveform(if (n == samples.size) samples else samples.copyOf(n), SR)
        rec.decode(s)
        val text = rec.getResult(s).text.trim()
        s.release()
        val ns = System.nanoTime() - t
        lastDecodeMs = ns / 1e6
        lastPhraseS = n.toDouble() / SR
        return text
      }

      while (running) {
        if (paused && !wasPaused) { // muted mid-phrase: drop it, nothing more is heard
          vad.reset()
          phrase.clear()
          pending.clear()
          if (lastPartial.isNotEmpty()) onText?.invoke(lastPartial, true)
          lastPartial = ""
          speaking = false
        }
        wasPaused = paused
        val block = queue.poll(200, TimeUnit.MILLISECONDS) ?: continue
        val t = System.nanoTime()
        val pcm16k = down.process(block, inRate)
        pending.add(pcm16k, pcm16k.size)

        while (pending.size >= VAD_WINDOW) {
          val w = pending.take(VAD_WINDOW)
          vad.acceptWaveform(w)
          val nowSpeaking = vad.isSpeechDetected()
          if (nowSpeaking && !speaking) { // phrase starts: include the pre-roll
            phrase.clear()
            phrase.add(preroll.data, preroll.size)
            sinceLastPartial = 0
          }
          if (nowSpeaking) {
            phrase.add(w, w.size)
            sinceLastPartial += w.size
          } else {
            preroll.addKeepLast(w, (SR * PREROLL_S).toInt())
          }
          speaking = nowSpeaking

          // Finished phrases.
          while (!vad.empty()) {
            val seg = vad.front().samples
            vad.pop()
            val text = transcribe(seg, seg.size)
            debugSave(seg, text)
            if (text.isNotEmpty()) {
              onText?.invoke(text, true)
              sentences++
            } else if (lastPartial.isNotEmpty()) {
              onText?.invoke(lastPartial, true)
            }
            lastPartial = ""
            phrase.clear()
            sinceLastPartial = 0
          }
        }

        // Partial text about once a second while still speaking (skip if the queue is backing up).
        if (speaking && sinceLastPartial >= SR * PARTIAL_EVERY_S && queue.size < 50 && phrase.size > SR / 2) {
          sinceLastPartial = 0
          val text = transcribe(phrase.data, phrase.size)
          if (text.isNotEmpty() && text != lastPartial) {
            lastPartial = text
            onText?.invoke(text, false)
          }
        }

        busyNs += System.nanoTime() - t // includes any transcribing done above
        val wall = System.nanoTime() - wallStart
        if (wall > 2_000_000_000L) { // update the CPU share every ~2 s
          val share = busyNs.toDouble() / wall
          cpuShare = if (cpuShare == 0.0) share else cpuShare * 0.7 + share * 0.3
          busyNs = 0
          wallStart = System.nanoTime()
        }
      }
    } catch (e: InterruptedException) {
      // stopping
    } catch (e: Throwable) {
      lastError = e.toString()
      status = "error"
      Log.e(TAG, "captions failed", e)
    } finally {
      if (MicHook.listener === this) MicHook.listener = null
      vad?.release()
      rec?.release()
      if (status != "error" && status != "download failed") status = "off"
    }
  }

  private fun debugSave(seg: FloatArray, text: String) {
    val dir = debugDir ?: return
    var sum = 0.0
    var peak = 0f
    for (v in seg) { sum += v * v; peak = maxOf(peak, Math.abs(v)) }
    val rms = Math.sqrt(sum / maxOf(1, seg.size))
    Log.i(TAG, "phrase %.1f s, rms %.4f, peak %.3f, %.0f ms: \"%s\"".format(seg.size / 16000.0, rms, peak, lastDecodeMs, text))
    try {
      val n = debugCount++ % 10
      val f = java.io.File(dir, "phrase_$n.wav")
      val pcm = ByteBuffer.allocate(44 + seg.size * 2).order(ByteOrder.LITTLE_ENDIAN)
      pcm.put("RIFF".toByteArray()).putInt(36 + seg.size * 2).put("WAVEfmt ".toByteArray())
      pcm.putInt(16).putShort(1).putShort(1).putInt(SR).putInt(SR * 2).putShort(2).putShort(16)
      pcm.put("data".toByteArray()).putInt(seg.size * 2)
      for (v in seg) pcm.putShort((v.coerceIn(-1f, 1f) * 32767).toInt().toShort())
      f.writeBytes(pcm.array())
      java.io.File(dir, "phrase_$n.txt").writeText(text)
    } catch (e: Exception) {
      Log.w(TAG, "debug save failed", e)
    }
  }

  /** Growable float buffer. */
  private class FloatBuf(cap: Int) {
    var data = FloatArray(cap)
    var size = 0

    fun clear() {
      size = 0
    }

    fun add(src: FloatArray, n: Int) {
      if (size + n > data.size) data = data.copyOf(maxOf(data.size * 2, size + n))
      System.arraycopy(src, 0, data, size, n)
      size += n
    }

    /** Append, then keep only the last [keep] samples. */
    fun addKeepLast(src: FloatArray, keep: Int) {
      add(src, src.size)
      if (size > keep) {
        System.arraycopy(data, size - keep, data, 0, keep)
        size = keep
      }
    }

    fun take(n: Int): FloatArray {
      val out = data.copyOf(n)
      System.arraycopy(data, n, data, 0, size - n)
      size -= n
      return out
    }
  }

  /**
   * 48 kHz -> 16 kHz: low-pass (windowed sinc, cut-off 7.2 kHz) then keep every
   * 3rd sample. Other input rates are resampled linearly (rare on phones).
   */
  private class Downsampler {
    private val taps = 63
    private val h: FloatArray = FloatArray(taps).also { h ->
      val fc = 7200.0 / 48000.0
      var sum = 0.0
      for (i in 0 until taps) {
        val m = i - (taps - 1) / 2.0
        val sinc = if (m == 0.0) 2 * fc else Math.sin(2 * Math.PI * fc * m) / (Math.PI * m)
        val w = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (taps - 1))
        h[i] = (sinc * w).toFloat()
        sum += h[i]
      }
      for (i in 0 until taps) h[i] = (h[i] / sum).toFloat()
    }
    private var hist = FloatArray(taps - 1)
    private var phase = 0
    private var linPos = 0.0

    fun process(x: FloatArray, rate: Int): FloatArray {
      if (rate == SR) return x
      if (rate != 48000) { // generic linear resampler
        val step = rate.toDouble() / SR
        val out = ArrayList<Float>()
        while (linPos < x.size - 1) {
          val i = linPos.toInt()
          val f = (linPos - i).toFloat()
          out.add(x[i] * (1 - f) + x[i + 1] * f)
          linPos += step
        }
        linPos -= x.size
        return out.toFloatArray()
      }
      val buf = FloatArray(hist.size + x.size)
      System.arraycopy(hist, 0, buf, 0, hist.size)
      System.arraycopy(x, 0, buf, hist.size, x.size)
      val out = FloatArray((x.size - phase + 2) / 3)
      var o = 0
      var i = phase
      while (i < x.size) {
        var acc = 0f
        val base = i // buf index of the newest sample = i + taps - 1
        for (k in 0 until taps) acc += h[k] * buf[base + k]
        if (o < out.size) out[o++] = acc
        i += 3
      }
      phase = i - x.size
      System.arraycopy(buf, buf.size - hist.size, hist, 0, hist.size)
      return if (o == out.size) out else out.copyOf(o)
    }
  }
}
