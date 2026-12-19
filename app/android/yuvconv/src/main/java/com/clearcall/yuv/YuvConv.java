package com.clearcall.yuv;

import java.nio.ByteBuffer;

/**
 * Native camera-YUV / model-RGB conversion (see src/main/cpp/yuvconv.cpp).
 * All buffers must be direct. RGB buffers hold float32 NHWC, values in [0, 1].
 */
public final class YuvConv {
  static {
    System.loadLibrary("clearcall_yuv");
  }

  private YuvConv() {}

  /** I420 planes -> float RGB (w * h * 3 floats). */
  public static native void i420ToRgbF(
      ByteBuffer y, int strideY, ByteBuffer u, int strideU, ByteBuffer v, int strideV,
      int width, int height, ByteBuffer rgb);

  /** Float RGB (clamped to [0, 1]) -> I420 planes. */
  public static native void rgbFToI420(
      ByteBuffer rgb, int width, int height,
      ByteBuffer y, int strideY, ByteBuffer u, int strideU, ByteBuffer v, int strideV);

  /** Average brightness of a luma plane, 0 (black) .. 1 (white). */
  public static native float meanLuma(ByteBuffer y, int strideY, int width, int height);

  /**
   * Blend model output with model input by {@code strength} (0 = original, 1 = full AI),
   * convert to I420, and optionally denoise over time against the previous frame.
   *
   * @param denoise 0 = off, 1 = filter against the prev planes, 2 = only fill the prev planes
   * @param prevY tightly packed width*height bytes (prevU/prevV: ((w+1)/2)*((h+1)/2) each), or null when denoise = 0
   */
  public static native void blendToI420(
      ByteBuffer modelOut, ByteBuffer modelIn, float strength, int width, int height,
      ByteBuffer y, int strideY, ByteBuffer u, int strideU, ByteBuffer v, int strideV,
      ByteBuffer prevY, ByteBuffer prevU, ByteBuffer prevV, int denoise);
}
