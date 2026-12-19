// JS side of Noise cancel (native: android/denoise + android/app/.../audio).
// DeepFilterNet 3 removes background noise (fans, traffic, keyboards, chatter)
// from our microphone on this phone, before the audio is sent.
import { NativeModules, Platform } from 'react-native';

export type NoiseCancelStats = {
  available: boolean;
  enabled: boolean;
  status: string; // "on", "off", "loading model", "error", "unsupported mic format ..."
  sampleRate: number;
  channels: number;
  frames: number; // 10 ms blocks processed
  avgMs: number; // average time per 10 ms block
  maxMs: number;
  snrDb: number; // DeepFilterNet's estimate of how much louder the voice is than the noise
  strengthDb: number;
  error?: string;
};

const native = Platform.OS === 'android' ? NativeModules.NoiseCancel : undefined;

export const noiseCancelAvailable: boolean = !!native?.getConstants?.().available;

export const NoiseCancel = {
  setEnabled: (on: boolean): Promise<string> => native?.setEnabled(on) ?? Promise.resolve('not available'),
  /** 100 = remove as much noise as possible, ~15 = gentle (keeps a little room sound). */
  setStrength: (db: number) => native?.setStrength(db),
  getStats: (): Promise<NoiseCancelStats | null> => native?.getStats() ?? Promise.resolve(null),
};
