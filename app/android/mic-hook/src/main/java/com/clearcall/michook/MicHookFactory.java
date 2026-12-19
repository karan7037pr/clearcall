package com.clearcall.michook;

import com.android.build.api.instrumentation.AsmClassVisitorFactory;
import com.android.build.api.instrumentation.ClassContext;
import com.android.build.api.instrumentation.ClassData;
import com.android.build.api.instrumentation.InstrumentationParameters;

import org.objectweb.asm.ClassVisitor;
import org.objectweb.asm.MethodVisitor;
import org.objectweb.asm.Opcodes;

public abstract class MicHookFactory implements AsmClassVisitorFactory<InstrumentationParameters.None> {
    static final String TARGET = "org.webrtc.audio.WebRtcAudioRecord$AudioRecordThread";

    @Override
    public ClassVisitor createClassVisitor(ClassContext classContext, ClassVisitor next) {
        return new ClassVisitor(Opcodes.ASM9, next) {
            @Override
            public MethodVisitor visitMethod(int access, String name, String desc, String sig, String[] exceptions) {
                MethodVisitor mv = super.visitMethod(access, name, desc, sig, exceptions);
                return new MethodVisitor(Opcodes.ASM9, mv) {
                    @Override
                    public void visitMethodInsn(int op, String owner, String n, String d, boolean itf) {
                        if (op == Opcodes.INVOKEVIRTUAL && owner.equals("android/media/AudioRecord")
                                && n.equals("read") && d.equals("(Ljava/nio/ByteBuffer;I)I")) {
                            // Same stack in and out (AudioRecord, ByteBuffer, int -> int).
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, "com/clearcall/denoise/MicHook", "read",
                                    "(Landroid/media/AudioRecord;Ljava/nio/ByteBuffer;I)I", false);
                        } else {
                            super.visitMethodInsn(op, owner, n, d, itf);
                        }
                    }
                };
            }
        };
    }

    @Override
    public boolean isInstrumentable(ClassData classData) {
        return classData.getClassName().equals(TARGET);
    }
}
