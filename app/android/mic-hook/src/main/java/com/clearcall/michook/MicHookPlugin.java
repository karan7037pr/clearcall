package com.clearcall.michook;

import com.android.build.api.instrumentation.FramesComputationMode;
import com.android.build.api.instrumentation.InstrumentationParameters;
import com.android.build.api.instrumentation.InstrumentationScope;
import com.android.build.api.variant.AndroidComponentsExtension;

import org.gradle.api.Plugin;
import org.gradle.api.Project;

import kotlin.Unit;

/**
 * At build time, rewrites ONE call inside WebRTC's microphone thread
 * (org.webrtc.audio.WebRtcAudioRecord$AudioRecordThread):
 *
 *     audioRecord.read(byteBuffer, size)
 *  -> com.clearcall.denoise.MicHook.read(audioRecord, byteBuffer, size)
 *
 * MicHook.read does the real read and then cleans the 10 ms of audio in place,
 * before WebRTC hands it to echo cancellation and the encoder. Nothing else in
 * WebRTC changes.
 */
public class MicHookPlugin implements Plugin<Project> {
    @Override
    public void apply(Project project) {
        project.getPlugins().withId("com.android.application", p -> {
            AndroidComponentsExtension<?, ?, ?> ext = project.getExtensions().getByType(AndroidComponentsExtension.class);
            ext.onVariants(ext.selector().all(), variant -> {
                variant.getInstrumentation().transformClassesWith(
                        MicHookFactory.class, InstrumentationScope.ALL, params -> Unit.INSTANCE);
                variant.getInstrumentation().setAsmFramesComputationMode(FramesComputationMode.COPY_FRAMES);
                return Unit.INSTANCE;
            });
        });
    }
}
