package com.clearcall.denoise;

import java.nio.ByteBuffer;

/** Gets each 10 ms block of microphone audio (after noise cancel, if on). Runs on the audio thread: copy and return fast. */
public interface MicListener {
    void onMicAudio(ByteBuffer pcm16, int bytes, int sampleRate, int channels);
}
