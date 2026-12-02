#!/usr/bin/env bash
# Download AIM-UNet release weights into ./weights
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/weights"
mkdir -p "$DEST"

REPO="${GITHUB_REPO:-MT-Chuyen/AIM-UNet}"
TAG="${RELEASE_TAG:-v1.0.0}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

download() {
  local remote="$1"
  local local_name="$2"
  local out="$DEST/$local_name"
  if [[ -f "$out" && ! -L "$out" ]]; then
    echo "  skip (exists): $local_name"
    return 0
  fi
  [[ -L "$out" || -e "$out" ]] && rm -f "$out"
  echo "  → $local_name"
  curl -fL --retry 3 -o "$out" "${BASE}/${remote}"
}

echo "Downloading weights from ${BASE}"
download vmamba_small_e238_ema.pth aimunet_imagenet_backbone.pth
download aim_unet_busi_skc_fold0.pth aimunet_busi_skc_fold0.pth
download aim_unet_busi_skc_fold1.pth aimunet_busi_skc_fold1.pth
download aim_unet_busi_skc_fold2.pth aimunet_busi_skc_fold2.pth
download aim_unet_busi_skc_fold3.pth aimunet_busi_skc_fold3.pth
download aim_unet_busi_skc_fold4.pth aimunet_busi_skc_fold4.pth
echo "Done. Files in $DEST"
ls -lh "$DEST"/*.pth
