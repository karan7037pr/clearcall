# Third-party software and models

ClearCall bundles or downloads the following. Each is used under its own licence, listed here. The full licence texts are at the linked sources.

## Bundled in the Android app

| Component | Used for | Licence | Source |
|---|---|---|---|
| React Native, React | App framework | MIT | https://github.com/facebook/react-native |
| react-native-webrtc | WebRTC bindings for React Native | MIT | https://github.com/react-native-webrtc/react-native-webrtc |
| WebRTC (Jitsi build, `org.jitsi:webrtc`) | Calls: audio, video, data channels | BSD-3-Clause | https://github.com/jitsi/webrtc |
| Socket.IO client | Signaling | MIT | https://github.com/socketio/socket.io |
| TensorFlow Lite (LiteRT), GPU delegate | Runs the Enhance model | Apache-2.0 | https://github.com/tensorflow/tensorflow |
| MobileIE (weights converted to TFLite: `mobileie_*.tflite`) | Enhance (low-light) | Apache-2.0 | https://github.com/AVC2-UESTC/MobileIE |
| DeepFilterNet / libDF (`libdf.so`, built from v0.5.6) and the DeepFilterNet 3 model (`DeepFilterNet3_onnx.dfmodel`) | Noise cancel | MIT or Apache-2.0 (dual) | https://github.com/Rikorose/DeepFilterNet |
| sherpa-onnx 2.0.4 (`sherpa-onnx-2.0.4.aar`) | Speech recognition + voice activity detection engine | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| ONNX Runtime (statically linked inside sherpa-onnx) | Runs the speech models | MIT | https://github.com/microsoft/onnxruntime |
| Silero VAD (`vad/silero_vad.onnx`) | Finds when someone is speaking | MIT | https://github.com/snakers4/silero-vad |
| ASM (used at build time only, by `mic-hook`) | Rewrites one call in WebRTC's mic thread | BSD-3-Clause | https://asm.ow2.io |

## Downloaded by the app on first use of captions

| Component | Licence | Attribution |
|---|---|---|
| NVIDIA `stt_en_fastconformer_hybrid_large_pc`, int8 ONNX conversion by the sherpa-onnx project | **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/) | Model by NVIDIA (https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_pc). Converted to ONNX and quantized to int8 by k2-fsa/sherpa-onnx. |

## Server

| Component | Licence | Source |
|---|---|---|
| Socket.IO | MIT | https://github.com/socketio/socket.io |

## Used only in the `ml/` research tools (not shipped)

| Component | Licence | Source |
|---|---|---|
| LiteIE | Apache-2.0 | https://github.com/mubaisam/LiteIE |
| SCI | MIT | https://github.com/vis-opt-group/SCI |
| YuNet face detector (OpenCV Zoo) | MIT | https://github.com/opencv/opencv_zoo |
| Moonshine (English models) | MIT | https://github.com/moonshine-ai/moonshine |
| NVIDIA Parakeet TDT models | CC BY 4.0 | https://huggingface.co/nvidia |
| OpenAI Whisper | MIT | https://github.com/openai/whisper |
| DNSMOS (quality scoring) | MIT (DNS Challenge repo) | https://github.com/microsoft/DNS-Challenge |
| VCTK noisy speech test set | CC BY 4.0 | https://datashare.ed.ac.uk/handle/10283/2791 |
| Mozilla Common Voice (Indian-accent subset) | CC0 | https://commonvoice.mozilla.org |
| LOL low-light dataset | Research use (see source) | https://daooshee.github.io/BMVC2018website/ |
| TalkingHead-1KH (optional, for face training) | Per-video licences, CC-BY videos only (rechecked by the notebook) | https://github.com/tcwang0509/TalkingHead-1KH |
