#!/usr/bin/env python3
"""CLI: python predict.py ..."""
import runpy

if __name__ == "__main__":
    runpy.run_module("aimunet.predict", run_name="__main__")
