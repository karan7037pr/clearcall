<p align="center">
  <img src="app/assets/brand/clearcall-logo-512.png" alt="ClearCall logo" width="120" />
</p>

<h1 align="center">ClearCall</h1>

<p align="center">
  One-to-one video calls with on-device AI: low-light enhancement, noise cancelling and live captions.<br/>
  Android app (React Native) · browser client · tiny Node.js signaling server.
</p>

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [How a call works](#how-a-call-works)
4. [The AI features, in detail](#the-ai-features-in-detail)
   - [Enhance (low-light video)](#1-enhance-low-light-video)
   - [Noise cancel (DeepFilterNet 3)](#2-noise-cancel-deepfilternet-3)
   - [Live captions](#3-live-captions)
5. [Other call features](#other-call-features)
6. [Repository layout](#repository-layout)
7. [Running it](#running-it)
8. [Building the native pieces](#building-the-native-pieces)
9. [The `ml/` workspace (research and benchmarks)](#the-ml-workspace)
10. [Measured results](#measured-results)
11. [Privacy](#privacy)
12. [Known limits and what's next](#known-limits-and-whats-next)
13. [Credits and licences](#credits-and-licences)

---

## What it does

| Feature | Where it runs | What it uses |
|---|---|---|
| **Video call** (phone ↔ phone, or phone ↔ browser) | Phones / browser, peer to peer | WebRTC (`react-native-webrtc`, Jitsi WebRTC build), Socket.IO signaling |
| **Enhance**: brightens and cleans your camera in the dark before it is sent | Your phone (GPU) | MobileIE low-light model, TensorFlow Lite, float16 |
| **Noise**: removes fans, traffic, keyboards and chatter from your mic before it is sent | Your phone (CPU) | DeepFilterNet 3 (Rust `libdf`, ONNX) |
| **CC**: live captions of what the other person says | The *speaker's* device | Phone: NVIDIA FastConformer English (int8) + Silero VAD via sherpa-onnx, fully offline. Browser: Chrome's Web Speech API |
| **Speaker**: loudspeaker / earpiece / headset routing | Phone | Android `AudioManager` |
| **Stats**: bitrate, resolution, fps, round-trip time, AI timings | Phone | WebRTC `getStats()` + native counters |
| Screen stays on during calls | Phone | `FLAG_KEEP_SCREEN_ON` |

The call screen has two rows of buttons:

```
Row 1 (AI + info):   Enhance · Noise · CC · Stats
Row 2 (call):        Mute · Cam off · Flip · Speaker · End
```

---

## Architecture

```mermaid
flowchart LR
  subgraph PhoneA["Android phone (React Native app)"]
    direction TB
    UIA["JS / React UI<br/>useCall hook"]
    WA["WebRTC<br/>(react-native-webrtc)"]
    NA["Native modules (Kotlin/Java/C++)<br/>Enhance · Noise · Captions · Audio route"]
    UIA <--> WA
    UIA <--> NA
    NA <--> WA
  end

  subgraph Server["Node.js server (server/)"]
    SIG["Socket.IO signaling<br/>rooms of 2"]
    WEB["Web client files<br/>(public/)"]
    MOD["/models/…<br/>captions model download"]
  end

  subgraph Browser["Browser (Chrome)"]
    WB["Web client<br/>WebRTC + Web Speech API"]
  end

  UIA -- "join room, offer / answer / ICE" --> SIG
  WB -- "join room, offer / answer / ICE" --> SIG
  WEB -. "page + client.js" .-> WB
  MOD -. "first use of captions<br/>(SHA-256 checked)" .-> NA
  WA <== "audio + video + captions data channel<br/>(direct, encrypted DTLS-SRTP)" ==> WB
```

**Three parts, three jobs:**

| Part | Job | Tech |
|---|---|---|
| `app/` | The Android app: camera, mic, call UI and all on-device AI | React Native 0.89 (CLI), TypeScript, Kotlin, Java, C++ (JNI), WebRTC |
| `server/` | Introduces the two sides of a call, serves the browser client, serves the captions model | Node.js 22, Socket.IO 4, plain `http` |
| `ml/` | Research: choosing, testing, converting and training models. Not needed to run the app | Python, PyTorch, ONNX, TensorFlow Lite, sherpa-onnx |

**The server never sees audio or video.** It only relays a few small text messages so the two sides can find each other. After that, media flows directly between the devices, encrypted by WebRTC (DTLS-SRTP).

---

## How a call works

```mermaid
sequenceDiagram
  participant A as Phone A (first in room)
  participant S as Signaling server
  participant B as Phone B / browser

  A->>S: join { roomId }
  S-->>A: joined { peers: [] }
  B->>S: join { roomId }
  S-->>B: joined { peers: [A] }
  S-->>A: peer-joined { B }
  Note over A: A creates the offer
  A->>S: signal { offer }
  S-->>B: signal { offer }
  B->>S: signal { answer }
  S-->>A: signal { answer }
  A->>S: signal { ICE candidates }
  B->>S: signal { ICE candidates }
  Note over A,B: WebRTC connects directly (STUN finds public addresses)
  A-->>B: audio + video + "captions" data channel
```

- **Rooms** hold at most two people (`MAX_PEERS_PER_ROOM = 2`); a third gets `room-full`.
- **NAT traversal** uses Google's public STUN server. No TURN relay yet (see [limits](#known-limits-and-whats-next)).
- The **captions data channel** is created on both sides as a *negotiated* channel (`label "captions"`, `id 0`), so it needs no extra signaling.

Full signaling protocol (Socket.IO events):

| Direction | Event | Payload |
|---|---|---|
| client → server | `join` | `{ roomId }` |
| server → client | `joined` | `{ roomId, peers }` (peers already in the room) |
| server → client | `room-full` | `{ roomId }` |
| server → client | `peer-joined` | `{ peerId }` (the peer already waiting creates the offer) |
| client → server | `signal` | `{ roomId, data }` (offer / answer / candidate) |
| server → client | `signal` | `{ from, data }` |
| client → server | `leave` | `{ roomId }` |
| server → client | `peer-left` | `{ peerId }` |

---

## The AI features, in detail

### 1. Enhance (low-light video)

Brightens your camera in dark rooms **before** it is encoded and sent, so the other person gets a clear picture without any work on their side.

```mermaid
flowchart LR
  CAM["Camera frame<br/>(YUV)"] --> PROC["LowLightProcessor<br/>(WebRTC video effect 'enhance')"]
  PROC --> CONV["YUV → RGB"]
  CONV --> AI["MobileIE model<br/>TFLite GPU, float16<br/>(own thread, pipelined)"]
  AI --> BACK["RGB → YUV<br/>blend by room brightness"]
  BACK --> ENC["WebRTC encoder → network"]
```

- **Plug-in point:** `react-native-webrtc`'s video effects API. `LowLightPackage` registers a `VideoFrameProcessor` under the name `enhance`; the JS side turns it on with `track._setVideoEffects(['enhance'])`.
- **Model:** MobileIE (Apache-2.0), exported to TFLite at 640×480 and 320×240 (both orientations), in `app/android/app/src/main/assets/mobileie_*.tflite`. It runs in float16 on the GPU delegate.
- **Pipelined:** the model works on frame N on its own thread while the camera thread prepares the next frame, so a frame comes out every `max(AI time, prep time)` instead of the sum (about one frame of extra delay).
- **Adaptive:**
  - The effect strength follows room brightness: full in the dark, fading to none in a bright room so faces aren't washed out.
  - If the phone can't keep up at full size, it drops to half size (320×240) and resizes back up.
- **Code:** `app/android/app/src/main/java/com/clearcall/lowlight/` and `app/src/lowlight.ts`.

### 2. Noise cancel (DeepFilterNet 3)

Removes background noise from **your** microphone before WebRTC encodes it, so the other person hears only your voice.

```mermaid
flowchart LR
  MIC["Mic<br/>AudioRecord.read()<br/>48 kHz, 10 ms blocks"] --> HOOK["MicHook.read<br/>(build-time bytecode rewrite)"]
  HOOK --> DFN["NoiseCancel → libdf.so<br/>DeepFilterNet 3<br/>480 samples / 10 ms, in place"]
  DFN --> LIS["MicListener<br/>(live captions, optional)"]
  LIS --> APM["WebRTC audio processing<br/>→ Opus encoder → network"]
```

How it is wired in, without forking WebRTC:

- **Build-time hook** (`app/android/mic-hook/`): a small Gradle plugin uses AGP's `AsmClassVisitorFactory` to rewrite one call inside WebRTC's mic thread (`org.webrtc.audio.WebRtcAudioRecord$AudioRecordThread`). There, `AudioRecord.read(ByteBuffer, int)` becomes `com.clearcall.denoise.MicHook.read(...)`. `MicHook` calls the real `read`, then processes the buffer in place.
- **Native engine** (`app/android/denoise/`): `libdf.so` is DeepFilterNet's own Rust library (`libDF`, C API), cross-compiled for `arm64-v8a`. `denoise.cpp` loads it with `dlopen` and exposes `create / processPcm16 / setAtten / free` over JNI.
- **Model:** `DeepFilterNet3_onnx.dfmodel` (8 MB). It is the official `DeepFilterNet3_onnx.tar.gz`, renamed because Android's packager would unpack a `.gz` asset. At first use it is copied to app storage.
- **Safety:** the hook must never break a call. Any error inside noise cancelling or captions is caught, logged and switched off, and the raw audio goes through unchanged.
- **Code:** `denoise/src/main/java/com/clearcall/denoise/` (Java), `app/.../audio/NoiseCancelModule.kt`, `app/src/noisecancel.ts`.

### 3. Live captions

Shows what the other person says as text, about once a second while they talk, and as a full sentence (with punctuation and capitals) when they pause.

**Key idea: each side transcribes its *own* voice and sends only the text.**

- It has the clean, full-quality mic sound, not the compressed call audio, so recognition is much better.
- The work is shared: each device only transcribes one voice.
- Text is tiny, so captions keep flowing even when the network is too weak for good audio.

```mermaid
sequenceDiagram
  participant V as Viewer (taps CC)
  participant S as Speaker's device
  V->>S: data channel {type:"want", on:true}
  Note over S: starts its captioner<br/>(downloads model on first use)
  S-->>V: {type:"status", text:"…downloading (45%)"}
  loop while speaking
    S-->>V: {type:"text", text:"Hello can you", final:false}
  end
  S-->>V: {type:"text", text:"Hello, can you hear me?", final:true}
  V->>S: {type:"want", on:false}
  Note over S: captioner stops
```

**On the phone (fully offline):**

```mermaid
flowchart LR
  MIC["Mic after noise cancel<br/>48 kHz"] --> DS["Low-pass + ÷3<br/>→ 16 kHz"]
  DS --> VAD["Silero VAD<br/>finds each phrase"]
  VAD -- "while speaking, every ~1 s" --> ASR["FastConformer English<br/>int8 (sherpa-onnx)<br/>2 threads"]
  VAD -- "after a 0.5 s pause" --> ASR
  ASR --> DC["data channel → other person"]
```

- **Engine:** sherpa-onnx 2.0.4 Android AAR (`app/android/app/libs/`), an offline transducer recognizer, plus the Silero VAD (bundled, 0.6 MB).
- **Model:** NVIDIA `stt_en_fastconformer_hybrid_large_pc` (CC BY 4.0), int8 ONNX, 137 MB. It was chosen by measuring accuracy on **Indian-accented English** (see [results](#measured-results)).
- **Downloaded on first use, not in the app** (it would be two-thirds of the app's size):
  1. The first time captions are needed, `ModelStore.kt` downloads the 4 files from `GET <server>/models/asr-fastconformer-en/<file>`.
  2. Each file's size and SHA-256 are checked against values compiled into the app. A file that doesn't match is deleted, never loaded.
  3. The files are kept in app storage, so the download happens once.
  4. Both sides see the progress.
- **Muted means muted:** nothing is transcribed while the mic is muted.
- **The speaker always knows:** while their voice is being captioned, their screen says so.

**In the browser:** Chrome's Web Speech API (`webkitSpeechRecognition`, `en-IN`). This sends the laptop's audio to Google's speech service, and the page says so while it is captioning.

**Code:** `app/.../captions/` (`Captions.kt`, `CaptionsModule.kt`, `ModelStore.kt`), `app/src/captions.ts`, `server/public/client.js`.

---

## Other call features

- **Speaker / earpiece** (`AudioRouteModule.kt`): calls start on the loudspeaker, because WebRTC otherwise plays "voice communication" audio through the earpiece. Wired, USB and Bluetooth headsets take priority automatically.
- **Screen stays on** (`KeepAwakeModule.kt`): only while the call screen is open.
- **Quality presets** (`app/src/config.ts`): `normal`, and `weak` (240p, 150 kbps, 15 fps) for testing bad networks. The weak mode button was removed from the UI, but `changeQuality` is still available in `useCall`.
- **Server address default** (`config.ts`): the app uses the same computer it loaded its JavaScript from (Metro), on port 3000. So it is `localhost` over USB and the laptop's Wi-Fi IP over Wi-Fi, without typing.

---

## Repository layout

```
clearcall/
├── app/                          React Native Android app
│   ├── src/
│   │   ├── call/useCall.ts       the call: WebRTC, signaling, data channel, all feature state
│   │   ├── call/signaling.ts     Socket.IO client
│   │   ├── screens/              HomeScreen, CallScreen, SpeedTestScreen
│   │   ├── lowlight.ts           JS bridge: Enhance
│   │   ├── noisecancel.ts        JS bridge: Noise cancel
│   │   ├── captions.ts           JS bridge + caption message protocol
│   │   ├── audioroute.ts         JS bridge: speaker routing, keep screen on
│   │   └── config.ts             server address, ICE servers, quality presets
│   ├── android/
│   │   ├── app/src/main/java/com/clearcall/
│   │   │   ├── lowlight/         Enhance: TFLite GPU pipeline, WebRTC video effect
│   │   │   ├── audio/            NoiseCancelModule, AudioRouteModule, KeepAwakeModule
│   │   │   └── captions/         Captions engine, model download, RN bridge
│   │   ├── app/src/main/assets/  MobileIE .tflite, DeepFilterNet 3 model, Silero VAD
│   │   ├── app/libs/             sherpa-onnx-2.0.4.aar
│   │   ├── denoise/              Android library: MicHook, NoiseCancel, JNI, libdf.so
│   │   └── mic-hook/             Gradle plugin that rewrites WebRTC's mic read (ASM)
│   └── assets/brand/             logo (SVG + PNG)
├── server/
│   ├── index.js                  signaling + static web client + /models route
│   ├── public/                   browser client (index.html, client.js)
│   ├── fetch-models.sh           downloads + verifies the captions model into models/
│   └── smoke-test.js             end-to-end signaling test
└── ml/                           research, benchmarks, conversion, training (see below)
```

---

## Running it

### Requirements

- **Node.js 22+**
- **JDK 17** and the **Android SDK** (with `ANDROID_HOME` set). Android Studio installs both.
- An Android phone (**arm64**, Android 7+) with USB debugging enabled. Noise cancel ships only for `arm64-v8a`.
- For the browser side: **Chrome** (desktop) for live captions.

### 1. Server

```bash
cd server
npm install
./fetch-models.sh   # once: captions model (~131 MB) into server/models/
npm start           # http://localhost:3000  (web client at /)
npm test            # signaling smoke test
```

### 2. App

```bash
cd app
npm install
npm start                                    # Metro (JS bundler) on :8081
npx react-native run-android --no-packager   # build + install (second terminal)
```

### 3. Connect the phone to your computer

**Over USB:**

```bash
adb reverse tcp:3000 tcp:3000   # server
adb reverse tcp:8081 tcp:8081   # Metro
```

> Every reinstall of the app, and every USB reconnect, drops these links. Run them again if the app says it can't reach the server.

**Over Wi-Fi (no cable):** the phone and computer must be on the same network.

1. Shake the phone, open **Change Bundle Location**, and enter `<computer's Wi-Fi IP>:8081`.
2. Reload. The server address on the home screen fills in automatically.
3. Optional, to install over Wi-Fi: run `adb tcpip 5555` once over USB, then `adb connect <phone IP>:5555`.

### 4. Make a call

1. **Phone:** tap **New** to get a room code, then **Join call**.
2. **Computer:** open `http://localhost:3000/?room=<code>` in Chrome and join.
3. Try **Enhance** in a dark room, **Noise** with a fan running, and **CC** on the side that wants to read.

> Testing both ends in one room causes acoustic feedback (howling). Mute the computer's speakers or use headphones on one side.

---

## Building the native pieces

The prebuilt binaries are committed, so a normal build needs none of this. These are the steps to rebuild them.

| Binary | How to rebuild |
|---|---|
| `denoise/src/main/jniLibs/arm64-v8a/libdf.so` | `ml/audio/build_libdf_android.sh`. It needs Rust (`rustup`) plus the Android NDK. It clones DeepFilterNet v0.5.6 and builds `libDF` with the `capi` feature for `aarch64-linux-android`. |
| `app/libs/sherpa-onnx-2.0.4.aar` | The official sherpa-onnx v2.0.4 Android release (static-link ONNX Runtime build). |
| `assets/mobileie_*.tflite` | `ml/llie/export_tflite.py` |
| `assets/DeepFilterNet3_onnx.dfmodel` | The official `DeepFilterNet3_onnx.tar.gz` from DeepFilterNet v0.5.6, renamed. |
| `assets/vad/silero_vad.onnx` | From the sherpa-onnx `asr-models` release. |
| Captions model (server) | `server/fetch-models.sh` |

---

## The `ml/` workspace

Python tools used to pick, test and prepare every model. Large inputs and outputs (`third_party/`, `results/`, `export/`, `.venv/`) are not in git. See `ml/README.md` for setup.

| Folder | What it contains |
|---|---|
| `ml/llie/` | Low-light model comparison (MobileIE, LiteIE, SCI): speed, brightness, noise, PSNR/SSIM on LOL; TFLite export |
| `ml/audio/denoise_test.py` | Offline DeepFilterNet 3 test on VCTK noisy speech, scored with DNSMOS + STOI, with an HTML report |
| `ml/audio/asr_compare.py`, `asr_indian.py` | Caption model shoot-out: word error rate and speed, including Indian-accented English (Common Voice) |
| `ml/audio/build_libdf_android.sh` | Builds `libdf.so` for Android |
| `ml/sr/` | **Experimental** face-only super-resolution: YuNet face detector + tracker, a small FaceSRNet, a dataset builder from any video (call-like VP8/H.264 compression) and GPU training (L1 + VGG + PatchGAN). Not shipped in the app yet. |
| `ml/colab/` | Generates a Colab notebook for training the face model on a GPU with Google Drive storage |

---

## Measured results

Measured on a MediaTek Dimensity 7300 phone and a laptop CPU during development.

**Noise cancel (DeepFilterNet 3):**

| | Result |
|---|---|
| Speed on the phone | ~1.8–2.1 ms average per 10 ms of audio (about 20% of one core) |
| Overall quality (DNSMOS OVRL), normal noise | noisy 2.80 → **3.19** (clean speech: 3.21) |
| Overall quality (DNSMOS OVRL), hard noise | noisy 2.33 → **3.08** |

**Captions: word error rate on Indian-accented English** (150 speakers, Common Voice; "phone-like" = treble cut like a phone mic):

| Model | As recorded | Phone-like | Size | Laptop speed (1 core) |
|---|---|---|---|---|
| Streaming Zipformer 20M (first try) | ~55%* | n/a | 34 MB | 23 ms per s of audio |
| Moonshine tiny | 24.8% | 31.2% | 43 MB | 21 ms per s |
| Moonshine base | 17.1% | 17.8% | 141 MB | 47 ms per s |
| Whisper small.en | 11.0% | 12.1% | 374 MB | 482 ms per s |
| Parakeet TDT 110M | 8.8% | 9.2% | 135 MB | 46 ms per s |
| **FastConformer English (chosen)** | **6.5%** | **6.4%** | 135 MB | 48 ms per s |
| Parakeet TDT 0.6B v2 | 5.9% | 5.8% | 660 MB | 197 ms per s |

\* Measured on the VCTK test set (British accents) instead.

On the phone, FastConformer transcribed a 7.6 s phrase in about 0.67 s.

**App size:** about 119 MB installed on an arm64 phone. Most of it is the captions engine (27 MB), React Native (28 MB), noise cancel (22 MB) and WebRTC (13 MB). The 137 MB captions model downloads only on first use.

---

## Privacy

- **Video and audio** go directly between the two devices, encrypted by WebRTC. The server never receives them.
- **Enhance and Noise cancel** run only on your phone.
- **Phone captions** run only on the phone. Only the resulting text is sent, and only to the other person in the call.
- **Browser captions** use Chrome's Web Speech API, which sends the browser user's audio to Google. The page says so while it is active.
- Nothing is transcribed while you're muted, and your screen shows when your voice is being captioned.

---

## Known limits and what's next

- **Local network only, for now.** To call anyone, anywhere, the following are needed:
  - the server on the internet with **HTTPS** (browsers need it for camera and mic, and Android release builds block plain `http`);
  - a **TURN relay** for mobile networks that block direct connections;
  - a **standalone release APK** that doesn't load its code from a development computer.
- **Android only.** The iOS project exists but none of the native AI modules are ported.
- **Captions are English only.** Hindi and Hinglish would need another model (for example AI4Bharat IndicConformer or Whisper).
- **Face super-resolution** (`ml/sr/`) is research only: the first model was trained on too little data and over-fitted.
- The phone's own call audio processing makes voices slightly boomy, with a cut-off above 8 kHz. A "plain mic" mode measured fuller sound but was not kept.

---

## Credits and licences

ClearCall is built on open-source software and openly licensed models. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list and licence terms.
