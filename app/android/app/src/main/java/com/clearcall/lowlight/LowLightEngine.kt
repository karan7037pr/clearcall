package com.clearcall.lowlight

import android.content.Context
import android.util.Log
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate

/** Where the model runs. */
enum class Backend(val label: String) {
  GPU("GPU"),
  NPU("NPU (NNAPI)"),
  CPU("CPU"),
}

/** Bundled models: file prefix in assets and output scale. */
enum class Model(val asset: String, val scale: Int) {
  LOW_LIGHT("mobileie", 1), // MobileIE: brightens dark frames
}

/**
 * Runs one bundled model on one fixed frame size.
 *
 * Input is float32 RGB in [0, 1], NHWC (1, height, width, 3); output is
 * (1, height * scale, width * scale, 3). Outputs are not clamped; callers clamp.
 *
 * Not thread-safe. A GPU delegate must be used on the thread that created it.
 */
class LowLightEngine private constructor(
  val model: Model,
  val backend: Backend,
  val width: Int,
  val height: Int,
  private val interpreter: Interpreter,
  private val delegate: Delegate?,
) : Closeable {

  val input: FloatBuffer
  val output: FloatBuffer
  private val inputBytes: ByteBuffer = direct(width * height * 3)
  val outWidth = width * model.scale
  val outHeight = height * model.scale
  private val outputBytes: ByteBuffer = direct(outWidth * outHeight * 3)

  init {
    input = inputBytes.asFloatBuffer()
    output = outputBytes.asFloatBuffer()
  }

  /** The model's raw input / output memory (float32 NHWC), for native code. */
  val inputBuffer: ByteBuffer get() = inputBytes
  val outputBuffer: ByteBuffer get() = outputBytes

  /** Extra buffers of the right size, for double-buffering (pipelining). */
  fun newInputBuffer(): ByteBuffer = direct(width * height * 3)
  fun newOutputBuffer(): ByteBuffer = direct(outWidth * outHeight * 3)

  /** Runs the model from [inBuf] into [outBuf] (float32 NHWC). Returns the time in ms. */
  fun run(inBuf: ByteBuffer, outBuf: ByteBuffer): Double {
    inBuf.rewind()
    outBuf.rewind()
    val t = System.nanoTime()
    interpreter.run(inBuf, outBuf)
    return (System.nanoTime() - t) / 1e6
  }

  /** Runs the model on [input] and fills [output]. Returns the time in ms. */
  fun run(): Double {
    inputBytes.rewind()
    outputBytes.rewind()
    val t = System.nanoTime()
    interpreter.run(inputBytes, outputBytes)
    return (System.nanoTime() - t) / 1e6
  }

  override fun close() {
    interpreter.close()
    (delegate as? Closeable)?.close()
  }

  companion object {
    private const val TAG = "LowLightEngine"

    /** Model sizes bundled in assets (width x height). */
    val SIZES = listOf(640 to 480, 480 to 640, 320 to 240, 240 to 320)

    private fun direct(floats: Int): ByteBuffer =
      ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())

    private fun loadModel(context: Context, model: Model, width: Int, height: Int): MappedByteBuffer {
      context.assets.openFd("${model.asset}_${width}x$height.tflite").use { fd ->
        FileInputStream(fd.fileDescriptor).use { stream ->
          return stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
      }
    }

    /** Creates an engine on exactly [backend], or throws if it can't run there. */
    fun create(
      context: Context,
      backend: Backend,
      width: Int,
      height: Int,
      model: Model = Model.LOW_LIGHT,
    ): LowLightEngine {
      val buffer = loadModel(context, model, width, height)
      val options = Interpreter.Options()
      var delegate: Delegate? = null
      when (backend) {
        Backend.GPU -> {
          delegate = GpuDelegate(
            GpuDelegate.Options()
              .setPrecisionLossAllowed(true)
              .setInferencePreference(GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED),
          )
          options.addDelegate(delegate)
        }
        Backend.NPU -> {
          delegate = NnApiDelegate(
            NnApiDelegate.Options()
              .setAllowFp16(true)
              .setExecutionPreference(NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED)
              .setUseNnapiCpu(false),
          )
          options.addDelegate(delegate)
        }
        Backend.CPU -> {
          options.setNumThreads(4)
          options.setUseXNNPACK(true)
        }
      }
      try {
        val interpreter = Interpreter(buffer, options)
        return LowLightEngine(model, backend, width, height, interpreter, delegate)
      } catch (t: Throwable) {
        (delegate as? Closeable)?.close()
        throw t
      }
    }

    /**
     * Creates an engine on the first backend that works, trying [preferred]
     * first, then GPU, NPU, CPU.
     */
    fun createBest(
      context: Context,
      preferred: Backend?,
      width: Int,
      height: Int,
      model: Model = Model.LOW_LIGHT,
    ): LowLightEngine {
      val order = (listOfNotNull(preferred) + listOf(Backend.GPU, Backend.NPU, Backend.CPU)).distinct()
      var last: Throwable? = null
      for (b in order) {
        try {
          return create(context, b, width, height, model)
        } catch (t: Throwable) {
          Log.w(TAG, "Backend ${b.label} unavailable for $model ${width}x$height: ${t.message}")
          last = t
        }
      }
      throw IllegalStateException("No backend could run the model", last)
    }
  }
}
