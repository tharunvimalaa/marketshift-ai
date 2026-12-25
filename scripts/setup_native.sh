#!/usr/bin/env bash
# Fetches the ONNX Runtime C++ package matching the pinned Python version. Verifies the checksum before unpacking.
set -euo pipefail
cd "$(dirname "$0")/.."
V=1.32.0
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) P=osx-arm64 ;;
  Linux-x86_64) P=linux-x64 ;;
  Linux-aarch64) P=linux-aarch64 ;;
  *) echo "unsupported platform: native inference targets will be skipped" >&2; exit 0 ;;
esac
[ -f third_party/onnxruntime/include/onnxruntime_cxx_api.h ] && { echo "onnxruntime already present"; exit 0; }
mkdir -p third_party
N="onnxruntime-$P-$V"
curl -fsSL -o third_party/ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v$V/$N.tgz"
WANT=$(grep " $N.tgz\$" scripts/onnxruntime.sha256 | cut -d' ' -f1 || true)
GOT=$( (command -v sha256sum >/dev/null && sha256sum third_party/ort.tgz || shasum -a 256 third_party/ort.tgz) | cut -d' ' -f1)
if [ -z "$WANT" ] || [ "$WANT" != "$GOT" ]; then echo "checksum missing or wrong for $N" >&2; rm third_party/ort.tgz; exit 1; fi
tar xzf third_party/ort.tgz -C third_party && mv "third_party/$N" third_party/onnxruntime && rm third_party/ort.tgz
echo "installed $N"
