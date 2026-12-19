#!/usr/bin/env bash
# Downloads the live-captions model the phone app fetches from this server
# (GET /models/asr-fastconformer-en/<file>) and checks every file's SHA-256.
#
# Model: NVIDIA stt_en_fastconformer_hybrid_large_pc (CC BY 4.0),
# converted to int8 ONNX by the sherpa-onnx project (k2-fsa).
set -euo pipefail
cd "$(dirname "$0")"

NAME=sherpa-onnx-nemo-fast-conformer-transducer-en-24500-int8
URL=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$NAME.tar.bz2
OUT=models/asr-fastconformer-en
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "Downloading $NAME (~107 MB)..."
curl -fL --progress-bar -o "$TMP/model.tar.bz2" "$URL"
tar xjf "$TMP/model.tar.bz2" -C "$TMP"

mkdir -p "$OUT"
for f in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt; do
  cp "$TMP/$NAME/$f" "$OUT/$f"
done
cat > "$OUT/NOTICE.txt" <<'NOTE'
Speech recognition model: NVIDIA stt_en_fastconformer_hybrid_large_pc
(https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_pc),
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Converted to ONNX and quantized to int8 by the sherpa-onnx project (k2-fsa).
NOTE

# Must match app/android/app/src/main/java/com/clearcall/captions/ModelStore.kt
(cd "$OUT" && sha256sum -c - <<'SUMS'
a4dfc9dc8ebac0be98239733a37d45725c133a67bc7c041ee33829074af46011  encoder.int8.onnx
800a2159c120d80480b0b67c4d75600f04e4b68d2b703ed22682e93272a542ca  decoder.int8.onnx
2c6b719177aa9bff94434450cb527a35b45911d240389bd7d225b76acc4a6cdf  joiner.int8.onnx
89c165b98df7af718ec0e872177279bfad4ade51331f1be92753c9583a1ef30d  tokens.txt
SUMS
)
echo "Done: $OUT"
