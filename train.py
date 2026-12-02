#!/usr/bin/env python3
"""CLI: python train.py ..."""
import runpy

if __name__ == "__main__":
    runpy.run_module("aimunet.train", run_name="__main__")
