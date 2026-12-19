package com.clearcall.denoise;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;

/**
 * Noise cancel state shared by the microphone hook (audio thread) and the UI.
 * DeepFilterNet 3 cleans each 10 ms block of 48 kHz mono audio before WebRTC
 * sends it. The model is loaded once, on first use, and kept for the app's life
 * (freeing it while the audio thread may be inside it would be unsafe).
 */
public final class NoiseCancel {
    private static final String TAG = "NoiseCancel";
    // Stored without a .gz suffix: Android's packager would unzip a .gz asset.
    public static final String MODEL_ASSET = "DeepFilterNet3_onnx.dfmodel";
    private static final String MODEL_FILE = "DeepFilterNet3_onnx.tar.gz";
    /** dB of noise reduction: 100 = remove as much as possible, ~15 = gentle. */
    public static volatile float attenDb = 100f;

    private static volatile boolean enabled;
    private static volatile long handle;
    private static volatile boolean loading;
    private static int hop;

    // Stats (written by the audio thread, read by the UI).
    public static volatile String status = "off";
    public static volatile String lastError = null;
    public static volatile int sampleRate;
    public static volatile int channels;
    public static volatile long frames;
    public static volatile double avgMs;
    public static volatile double maxMs;
    public static volatile float lsnr;
    private static int skipStats;

    private NoiseCancel() {}

    public static boolean isAvailable() {
        return DenoiseNative.isAvailable();
    }

    public static boolean isEnabled() {
        return enabled;
    }

    /** Turns noise cancel on or off. Loading the model happens on a background thread. */
    public static synchronized void setEnabled(Context context, boolean on) {
        enabled = on;
        if (!on) {
            status = "off";
            return;
        }
        if (!isAvailable()) {
            status = "not available on this phone";
            return;
        }
        resetStats();
        if (handle != 0) {
            status = "on";
            return;
        }
        if (loading) return;
        loading = true;
        status = "loading model";
        final Context app = context.getApplicationContext();
        new Thread(() -> {
            try {
                String path = copyModel(app);
                long t = System.nanoTime();
                long h = DenoiseNative.create(path, attenDb);
                if (h == 0) throw new IllegalStateException("model failed to load");
                hop = DenoiseNative.frameLength(h);
                handle = h;
                Log.i(TAG, String.format("model loaded in %.0f ms, frame %d samples",
                        (System.nanoTime() - t) / 1e6, hop));
                status = enabled ? "on" : "off";
            } catch (Throwable e) {
                lastError = String.valueOf(e.getMessage());
                status = "error";
                Log.e(TAG, "load failed", e);
            } finally {
                loading = false;
            }
        }, "NoiseCancelLoad").start();
    }

    public static void setAttenuation(float db) {
        attenDb = db;
        long h = handle;
        if (h != 0) DenoiseNative.setAtten(h, db);
    }

    public static void resetStats() {
        frames = 0;
        avgMs = 0;
        maxMs = 0;
        skipStats = 20;
        lastError = null;
    }

    static void process(AudioRecord record, ByteBuffer buffer, int bytes) {
        if (!enabled) return;
        long h = handle;
        if (h == 0) return;
        int rate = record.getSampleRate();
        int ch = record.getChannelCount();
        sampleRate = rate;
        channels = ch;
        if (rate != 48000 || ch != 1 || record.getAudioFormat() != AudioFormat.ENCODING_PCM_16BIT) {
            status = "unsupported mic format " + rate + " Hz x" + ch;
            return;
        }
        int samples = bytes / 2;
        if (hop <= 0 || samples % hop != 0) {
            status = "unsupported block " + samples;
            return;
        }
        long t = System.nanoTime();
        lsnr = DenoiseNative.processPcm16(h, buffer, samples);
        double ms = (System.nanoTime() - t) / 1e6;
        frames++;
        if (skipStats > 0) {  // first blocks include warm-up
            skipStats--;
            return;
        }
        avgMs = avgMs == 0 ? ms : avgMs * 0.98 + ms * 0.02;
        if (ms > maxMs) maxMs = ms;
        if (frames % 500 == 0) {  // every ~5 s
            Log.i(TAG, String.format("%.2f ms avg / %.2f ms max per 10 ms block, SNR %.1f dB", avgMs, maxMs, lsnr));
        }
    }

    static void fail(Throwable t) {
        enabled = false;
        status = "error";
        lastError = String.valueOf(t);
        Log.e(TAG, "noise cancel turned off after an error", t);
    }

    private static String copyModel(Context ctx) throws Exception {
        File f = new File(ctx.getFilesDir(), MODEL_FILE);
        if (f.exists() && f.length() > 0) return f.getAbsolutePath();
        File tmp = new File(ctx.getFilesDir(), MODEL_FILE + ".tmp");
        try (InputStream in = ctx.getAssets().open(MODEL_ASSET); OutputStream out = new FileOutputStream(tmp)) {
            byte[] b = new byte[1 << 16];
            int n;
            while ((n = in.read(b)) > 0) out.write(b, 0, n);
        }
        if (!tmp.renameTo(f)) throw new IllegalStateException("could not save model");
        return f.getAbsolutePath();
    }
}
