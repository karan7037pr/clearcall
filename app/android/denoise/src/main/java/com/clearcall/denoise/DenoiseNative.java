package com.clearcall.denoise;

import java.nio.ByteBuffer;

/** Thin JNI wrapper over DeepFilterNet's C API. */
public final class DenoiseNative {
    private static boolean loaded;

    static {
        try {
            System.loadLibrary("clearcall_denoise");
            loaded = true;
        } catch (UnsatisfiedLinkError e) {
            loaded = false;
        }
    }

    private DenoiseNative() {}

    /** True when libdf.so is shipped for this phone's CPU type. */
    public static boolean isAvailable() {
        return loaded && available();
    }

    static native boolean available();

    static native long create(String modelPath, float attenDb);

    static native int frameLength(long handle);

    static native void setAtten(long handle, float attenDb);

    static native float processPcm16(long handle, ByteBuffer pcm, int samples);

    static native void free(long handle);
}
