#!/usr/bin/env bash
# Builds DeepFilterNet's C library (libdf.so) for Android ARM64 phones and puts
# it where the app's :denoise module packages it.
# Needs: Rust (rustup) and the Android NDK the app already uses.
set -euo pipefail

ML="$(cd "$(dirname "$0")/.." && pwd)"
APP_ANDROID="$ML/../app/android"
SRC="$ML/third_party/DeepFilterNet"
NDK="${ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/28.2.13676358}"
API=24  # = minSdkVersion
TC="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
export PATH="$HOME/.cargo/bin:$PATH"

[ -d "$SRC" ] || git clone --depth 1 --branch v0.5.6 https://github.com/Rikorose/DeepFilterNet "$SRC"
rustup target add aarch64-linux-android

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$TC/aarch64-linux-android$API-clang"
export CC_aarch64_linux_android="$TC/aarch64-linux-android$API-clang"
export AR_aarch64_linux_android="$TC/llvm-ar"
# 16 KB page alignment (required by newer Android versions).
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"

cd "$SRC"
# The pinned `time` 0.3.2x does not compile on Rust >= 1.80 (E0282); take the fixed 0.3.x.
cargo update -p time
cargo rustc --release --lib -p deep_filter --target aarch64-linux-android \
  --no-default-features --features capi --crate-type cdylib

OUT="$APP_ANDROID/denoise/src/main/jniLibs/arm64-v8a"
mkdir -p "$OUT"
"$TC/llvm-strip" -o "$OUT/libdf.so" "target/aarch64-linux-android/release/libdf.so"
ls -la "$OUT/libdf.so"
echo "Done. Rebuild the app: cd app && npx react-native run-android"
