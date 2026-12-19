// JS side of the on-device Enhance filter (native code: android/.../lowlight).
// Enhance brightens our camera with AI before sending. It starts at full
// quality (640x480) and drops to half size (320x240, plain resize back up) on
// phones that can't keep up.
import { NativeModules, Platform } from 'react-native';

export type LowLightBackend = 'auto' | 'gpu' | 'npu' | 'cpu';
export type EnhanceLevel = 'full' | 'half';

export type LowLightStats = {
  backend: string | null; // e.g. "GPU", null until the first frame
  level: string | null; // "Full" or "Half + resize"
  autoReason: string | null; // why the level was lowered, if it was
  modelWidth: number;
  modelHeight: number;
  frameWidth: number;
  frameHeight: number;
  modelMs: number; // average time inside the model
  totalMs: number; // average time for the whole frame (conversion + model)
  readMs: number; // camera frame -> YUV readback
  convertMs: number; // YUV <-> RGB conversion, both ways
  waitMs: number; // camera thread waiting for the AI thread (pipelined)
  brightness: number; // latest camera frame, 0 (black) .. 1 (white)
  strength: number; // AI effect applied, 0 .. 1 (more in the dark, none in a bright room)
  denoise: boolean;
  frames: number;
  error: string | null;
};

export type BenchmarkResult = {
  backend: string;
  width: number;
  height: number;
  ok: boolean;
  medianMs?: number;
  minMs?: number;
  error?: string;
};

type NativeLowLight = {
  configure(options: { backend: LowLightBackend; level: EnhanceLevel }): void;
  getStats(): Promise<LowLightStats>;
  benchmark(): Promise<BenchmarkResult[]>;
};

const native: NativeLowLight | undefined = NativeModules.LowLight;

export const ENHANCE_EFFECT = 'enhance';
export const lowLightAvailable = Platform.OS === 'android' && !!native;

export const LowLight = {
  configure(backend: LowLightBackend = 'auto', level: EnhanceLevel = 'full') {
    native?.configure({ backend, level });
  },
  getStats(): Promise<LowLightStats | null> {
    return native ? native.getStats() : Promise.resolve(null);
  },
  benchmark(): Promise<BenchmarkResult[]> {
    return native ? native.benchmark() : Promise.reject(new Error('Low-light module not available'));
  },
};
