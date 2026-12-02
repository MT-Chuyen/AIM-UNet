"""MSVM-UNet-Tiny — requires external official repo (not vendored here)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def build_msvmunet(args=None):
    root = None
    if args is not None:
        root = getattr(args, "msvm_root", None)
    root = Path(root or os.environ.get("MSVM_UNET_ROOT", "")).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            "msvmunet needs the official MSVM-UNet codebase.\n"
            "  export MSVM_UNET_ROOT=/path/to/MSVM-UNet\n"
            f"Got: {root}"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for key in list(sys.modules):
        if key == "model" or key.startswith("model."):
            sys.modules.pop(key, None)
    cwd = os.getcwd()
    os.chdir(root)
    try:
        from model.msvm_unet.vmamba import csms6s as cs
        from model.msvm_unet.vmamba import csm_triton as ct
        import model.msvm_unet.vmamba.vmamba as vm

        for n in ("CrossScanTriton", "CrossScanTritonF", "CrossScanTriton1b1", "CrossScanTriton1b1F"):
            cls = getattr(ct, n)
            cls.forward = staticmethod(cs.CrossScan.forward)
            cls.backward = staticmethod(cs.CrossScan.backward)
        for n in ("CrossMergeTriton", "CrossMergeTritonF"):
            cls = getattr(ct, n)
            cls.forward = staticmethod(cs.CrossMerge.forward)
            cls.backward = staticmethod(cs.CrossMerge.backward)
        vm.SelectiveScanOflex = cs.SelectiveScanMamba
        vm.SelectiveScanCore = cs.SelectiveScanMamba
        from model import build_model as msvm_build

        return msvm_build(
            "msvm_unet",
            in_channels=3,
            num_classes=1,
            encoder=("tiny", {"pretrained": True}),
        )
    finally:
        os.chdir(cwd)
