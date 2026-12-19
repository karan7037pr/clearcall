package com.clearcall.denoise;

import android.media.AudioRecord;

import java.nio.ByteBuffer;

/**
 * Called from WebRTC's microphone thread instead of AudioRecord.read(ByteBuffer, int)
 * (the call is redirected at build time by the com.clearcall.michook Gradle plugin).
 * Must never throw: a crash here would kill the call's audio.
 */
public final class MicHook {
    /** Optional extra consumer of mic audio (live captions). */
    public static volatile MicListener listener;

    private MicHook() {}

    public static int read(AudioRecord record, ByteBuffer buffer, int size) {
        int n = record.read(buffer, size);
        if (n > 0) {
            try {
                MicProbe.before(record, buffer, n);
            } catch (Throwable ignored) {
            }
            try {
                NoiseCancel.process(record, buffer, n);
            } catch (Throwable t) {
                NoiseCancel.fail(t);
            }
            try {
                MicProbe.after(buffer, n);
            } catch (Throwable ignored) {
            }
            MicListener l = listener;
            if (l != null) {
                try {
                    l.onMicAudio(buffer, n, record.getSampleRate(), record.getChannelCount());
                } catch (Throwable t) {
                    listener = null;  // never let captions break the call's audio
                    android.util.Log.e("MicHook", "mic listener removed after an error", t);
                }
            }
        }
        return n;
    }
}
