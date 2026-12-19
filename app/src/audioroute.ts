// Call audio route (native: android/app/.../audio/AudioRouteModule.kt).
import { NativeModules, Platform } from 'react-native';

export type AudioRouteName = 'speaker' | 'earpiece' | 'headset' | 'default' | 'other';

const native = Platform.OS === 'android' ? NativeModules.AudioRoute : undefined;

const keepAwake = Platform.OS === 'android' ? NativeModules.KeepAwake : undefined;

/** Keep the screen on (during calls). */
export const KeepAwake = {
  set: (on: boolean) => keepAwake?.set(on),
};

export const AudioRoute = {
  /** true = loudspeaker (hands-free), false = earpiece. Headphones always win. */
  setSpeaker: (on: boolean): Promise<AudioRouteName> =>
    native ? native.setSpeaker(on) : Promise.resolve('default'),
  reset: () => native?.reset(),
};
