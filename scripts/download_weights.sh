#!/usr/bin/env bash
# Download AIM-UNet release weights into ./weights
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/weights"
mkdir -p "$DEST"

REPO="${GITHUB_REPO:-MT-Chuyen/AIM-UNet}"
TAG="${RELEASE_TAG:-v1.0.0}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

files=(
  aimunet_imagenet_backbone.pth
  aimunet_busi_skc_fold0.pth
  aimunet_busi_skc_fold1.pth
  aimunet_busi_skc_fold2.pth
  aimunet_busi_skc_fold3.pth
  aimunet_busi_skc_fold4.pth
)

echo "Downloading weights from ${BASE}"
for f in "${files[@]}"; do
  out="$DEST/$f"
  if [[ -f "$out" && ! -L "$out" ]]; then
    echo "  skip (exists): $f"
    continue
  fi
  [[ -e "$out" ]] && rm -f "$out"
  echo "  → $f"
  curl -fL --retry 3 -o "$out" "${BASE}/${f}"
done
echo "Done. Files in $DEST"
ls -lh "$DEST"/*.pth
