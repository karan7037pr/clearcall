package com.clearcall.denoise;

import android.media.AudioRecord;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Debug tool: records the call's mic audio at two points, raw from the phone
 * ("pre", after Android's own call processing) and after Noise cancel ("post"),
 * to find where the voice loses its treble.
 * Start from a computer:  adb shell setprop debug.clearcall.probe 1   (2, 3, ... for later runs)
 * Files (15 s each): /data/data/com.clearcall/cache/micprobe/{pre,post}.wav + info.txt
 */
public final class MicProbe {
    private static final String TAG = "MicProbe";
    private static final int SECONDS = 15;
    private static volatile File dir;
    private static long lastCheck;
    private static boolean active;
    private static ByteBuffer pre, post;
    private static int rate, channels;

    private MicProbe() {}

    public static void setDir(File cacheDir) {
        dir = new File(cacheDir, "micprobe");
    }

    private static String lastRun = "0";

    /** A new value of the property (not 0 and not the last one used) starts a recording. */
    private static boolean requested() {
        try {
            Class<?> sp = Class.forName("android.os.SystemProperties");
            String v = (String) sp.getMethod("get", String.class, String.class).invoke(null, "debug.clearcall.probe", "0");
            if ("0".equals(v) || v.equals(lastRun)) return false;
            lastRun = v;
            return true;
        } catch (Throwable t) {
            return false;
        }
    }


    /** Mic thread, before Noise cancel. */
    static void before(AudioRecord record, ByteBuffer buf, int n) {
        if (dir == null) return;
        if (!active) {
            long now = System.currentTimeMillis();
            if (now - lastCheck < 1000) return;
            lastCheck = now;
            if (!requested()) return;
            rate = record.getSampleRate();
            channels = record.getChannelCount();
            int bytes = rate * channels * 2 * SECONDS;
            pre = ByteBuffer.allocate(bytes);
            post = ByteBuffer.allocate(bytes);
            active = true;
            writeInfo(record);
            Log.i(TAG, "recording " + SECONDS + " s at " + rate + " Hz");
        }
        copy(buf, n, pre);
    }

    /** Mic thread, after Noise cancel. */
    static void after(ByteBuffer buf, int n) {
        if (!active) return;
        copy(buf, n, post);
        if (!post.hasRemaining() || !pre.hasRemaining()) {
            active = false;
            final ByteBuffer a = pre, b = post;
            new Thread(() -> {
                save("pre.wav", a);
                save("post.wav", b);
                Log.i(TAG, "saved to " + dir);
            }, "MicProbeSave").start();
        }
    }

    private static void copy(ByteBuffer src, int n, ByteBuffer dst) {
        ByteBuffer d = src.duplicate();
        d.position(0);
        d.limit(Math.min(n, Math.min(d.capacity(), dst.remaining())));
        dst.put(d);
    }

    private static void writeInfo(AudioRecord r) {
        StringBuilder s = new StringBuilder();
        s.append("audioSource=").append(r.getAudioSource())
                .append(" (1=MIC 6=VOICE_RECOGNITION 7=VOICE_COMMUNICATION 9=UNPROCESSED)\n");
        s.append("rate=").append(r.getSampleRate()).append(" channels=").append(r.getChannelCount()).append('\n');
        int session = r.getAudioSessionId();
        s.append("AEC available=").append(AcousticEchoCanceler.isAvailable()).append('\n');
        s.append("NS available=").append(NoiseSuppressor.isAvailable()).append('\n');
        s.append("AGC available=").append(AutomaticGainControl.isAvailable()).append('\n');
        try {
            if (r.getRoutedDevice() != null) {
                s.append("mic device type=").append(r.getRoutedDevice().getType())
                        .append(" name=").append(r.getRoutedDevice().getProductName()).append('\n');
            }
        } catch (Throwable ignored) {
        }
        s.append("session=").append(session).append('\n');
        s.append("noiseCancel=").append(NoiseCancel.isEnabled()).append('\n');
        try {
            dir.mkdirs();
            try (FileOutputStream o = new FileOutputStream(new File(dir, "info.txt"))) {
                o.write(s.toString().getBytes());
            }
        } catch (Exception e) {
            Log.w(TAG, "info failed", e);
        }
    }

    private static void save(String name, ByteBuffer pcm) {
        int len = pcm.position();
        ByteBuffer h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        h.put("RIFF".getBytes()).putInt(36 + len).put("WAVEfmt ".getBytes()).putInt(16)
                .putShort((short) 1).putShort((short) channels).putInt(rate).putInt(rate * channels * 2)
                .putShort((short) (channels * 2)).putShort((short) 16).put("data".getBytes()).putInt(len);
        try {
            dir.mkdirs();
            try (FileOutputStream o = new FileOutputStream(new File(dir, name))) {
                o.write(h.array());
                o.write(pcm.array(), 0, len);
            }
        } catch (Exception e) {
            Log.w(TAG, "save failed", e);
        }
    }
}
