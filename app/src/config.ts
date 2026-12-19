// App-wide settings for ClearCall.

import { NativeModules } from 'react-native';

// Where the signaling server runs. You can change it on the home screen.
// Default: the same computer this app's code was loaded from (Metro), port 3000.
//  - Phone on USB: Metro is at localhost (with `adb reverse tcp:3000 tcp:3000`).
//  - Phone on Wi-Fi: Metro is at the computer's Wi-Fi IP, so the server is too.
function signalingFromDevServer(): string {
  const scriptURL: string | undefined = NativeModules.SourceCode?.getConstants?.().scriptURL;
  const host = scriptURL?.match(/^https?:\/\/([^/:]+)/)?.[1];
  return host ? `http://${host}:3000` : 'http://localhost:3000';
}
export const DEFAULT_SIGNALING_URL = signalingFromDevServer();

// STUN lets each phone discover its public address. It's enough when both
// phones are on the same Wi-Fi or simple home networks. Calls across strict
// mobile-carrier NATs will need a TURN relay server later.
export const ICE_SERVERS = [{ urls: 'stun:stun.l.google.com:19302' }];

// Camera capture size. "Weak network" mode scales this down before sending.
export const CAPTURE = { width: 640, height: 480, frameRate: 30 };

// Quality modes. "weak" is the bad-network call we will later fix with AI:
// ~240p at 150 kbps and 15 fps.
export type QualityMode = 'normal' | 'weak';

export const QUALITY_PRESETS: Record<
  QualityMode,
  { label: string; maxBitrate?: number; scaleResolutionDownBy: number; maxFramerate?: number }
> = {
  normal: { label: 'Normal', scaleResolutionDownBy: 1 },
  weak: { label: 'Weak network (240p · 150 kbps)', maxBitrate: 150_000, scaleResolutionDownBy: 2, maxFramerate: 15 },
};
