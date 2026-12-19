package com.clearcall.captions

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The captions model is not inside the app (it would be ~2/3 of its size).
 * The first time captions are needed it is downloaded from the ClearCall server
 * (GET <server>/models/asr-fastconformer-en/<file>) into app storage.
 * Every file is checked against the SHA-256 below, so a broken or tampered
 * download is thrown away, never loaded.
 */
object ModelStore {
  private const val TAG = "ModelStore"
  const val NAME = "asr-fastconformer-en"

  // NVIDIA stt_en_fastconformer_hybrid_large_pc (CC BY 4.0), int8 ONNX by sherpa-onnx.
  private val FILES = listOf(
    Triple("encoder.int8.onnx", 131_113_521L, "a4dfc9dc8ebac0be98239733a37d45725c133a67bc7c041ee33829074af46011"),
    Triple("decoder.int8.onnx", 3_955_864L, "800a2159c120d80480b0b67c4d75600f04e4b68d2b703ed22682e93272a542ca"),
    Triple("joiner.int8.onnx", 1_408_182L, "2c6b719177aa9bff94434450cb527a35b45911d240389bd7d225b76acc4a6cdf"),
    Triple("tokens.txt", 11_433L, "89c165b98df7af718ec0e872177279bfad4ade51331f1be92753c9583a1ef30d"),
  )
  private val TOTAL = FILES.sumOf { it.second }

  fun dir(ctx: Context) = File(ctx.filesDir, "models/$NAME")

  /** Files already downloaded and verified (a ".ok" marker is written after the hash check). */
  fun isReady(ctx: Context) = FILES.all { (name, size) ->
    val f = File(dir(ctx), name)
    f.length() == size && File(dir(ctx), "$name.ok").exists()
  }

  /**
   * Download whatever is missing. [progress] gets 0..1. Throws on failure.
   * Runs on the captions worker thread; checks [keepGoing] so a stop() cancels it.
   */
  fun ensure(ctx: Context, serverUrl: String, progress: (Double) -> Unit, keepGoing: () -> Boolean) {
    val d = dir(ctx).apply { mkdirs() }
    var done = 0L
    for ((name, size, sha) in FILES) {
      val out = File(d, name)
      val ok = File(d, "$name.ok")
      if (out.length() == size && ok.exists()) {
        done += size
        progress(done.toDouble() / TOTAL)
        continue
      }
      ok.delete()
      val tmp = File(d, "$name.part")
      val url = URL("${serverUrl.trimEnd('/')}/models/$NAME/$name")
      Log.i(TAG, "downloading $url")
      val conn = (url.openConnection() as HttpURLConnection).apply {
        connectTimeout = 10_000
        readTimeout = 30_000
      }
      try {
        if (conn.responseCode != 200) throw Exception("server answered ${conn.responseCode} for $name")
        val md = MessageDigest.getInstance("SHA-256")
        var got = 0L
        conn.inputStream.use { input ->
          FileOutputStream(tmp).use { o ->
            val buf = ByteArray(256 * 1024)
            var lastReport = 0L
            while (true) {
              if (!keepGoing()) throw InterruptedException("stopped")
              val n = input.read(buf)
              if (n < 0) break
              o.write(buf, 0, n)
              md.update(buf, 0, n)
              got += n
              if (got > size) throw Exception("$name is bigger than expected")
              if (got - lastReport > 1_000_000) {
                lastReport = got
                progress((done + got).toDouble() / TOTAL)
              }
            }
          }
        }
        val hex = md.digest().joinToString("") { "%02x".format(it) }
        if (got != size || hex != sha) throw Exception("$name failed its integrity check")
        if (!tmp.renameTo(out)) throw Exception("could not save $name")
        ok.writeText(sha)
        done += size
        progress(done.toDouble() / TOTAL)
      } finally {
        conn.disconnect()
        tmp.delete()
      }
    }
  }

  fun path(ctx: Context, file: String) = File(dir(ctx), file).absolutePath
}
