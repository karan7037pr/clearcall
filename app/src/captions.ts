// Live captions (native: android/app/.../captions; sherpa-onnx with NVIDIA FastConformer English (int8) + Silero VAD).
//
// How captions flow in a call:
//   1. You tap CC -> we send {type:'want', on:true} over the call's data channel.
//   2. The OTHER side transcribes its own (noise-cancelled) mic and sends
//      {type:'text', text, final} back. Text is tiny, so it gets through even
//      when the audio breaks up on a weak network.
import { NativeEventEmitter, NativeModules, Platform } from 'react-native';

export type CaptionMessage =
  | { type: 'want'; on: boolean }
  | { type: 'text'; text: string; final: boolean }
  | { type: 'status'; text: string }; // e.g. still downloading the speech model

export type CaptionStats = {
  status: string;
  loadMs: number;
  cpuShare: number; // fraction of one CPU core used by captions
  lastDecodeMs: number; // time to transcribe the last phrase
  lastPhraseS: number; // its length in seconds
  dropped: number;
  sentences: number;
  error?: string;
};

const native = Platform.OS === 'android' ? NativeModules.Captions : undefined;
export const captionsEngineAvailable = !!native;

const emitter = native ? new NativeEventEmitter(native) : null;

export const CaptionsEngine = {
  /** serverUrl: where to download the speech model from the first time. */
  start: (serverUrl: string) => native?.start(serverUrl),
  stop: () => native?.stop(),
  setPaused: (paused: boolean) => native?.setPaused(paused),
  getStats: (): Promise<CaptionStats | null> => native?.getStats() ?? Promise.resolve(null),
  onText(cb: (text: string, final: boolean) => void) {
    const sub = emitter?.addListener('ClearCallCaption', (e: any) => cb(String(e.text), !!e.final));
    return () => sub?.remove();
  },
};

/** What to tell the other person about our captioner, from its native status. */
export function captionStatusForPeer(status: string | undefined): string {
  if (!status || status === 'on' || status === 'off') return '';
  const dl = status.match(/^downloading model (\d+)%/);
  if (dl) return `Getting captions ready: the other phone is downloading its speech model (${dl[1]}%)…`;
  if (status === 'loading model') return 'Getting captions ready…';
  if (status === 'download failed') return "Captions unavailable: the other phone couldn't download its speech model.";
  return 'Captions unavailable on the other phone.';
}

export function parseCaptionMessage(data: unknown): CaptionMessage | null {
  if (typeof data !== 'string') return null;
  try {
    const m = JSON.parse(data);
    if (m?.type === 'want' && typeof m.on === 'boolean') return m;
    if (m?.type === 'status' && typeof m.text === 'string') return { type: 'status', text: m.text.slice(0, 160) };
    if (m?.type === 'text' && typeof m.text === 'string' && typeof m.final === 'boolean') {
      return { type: 'text', text: m.text.slice(0, 500), final: m.final };
    }
  } catch {
    // ignore malformed messages
  }
  return null;
}
