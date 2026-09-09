#!/usr/bin/env python3
"""Compatibility-stable entry point for the generic native-Qwen exporter.

The implementation remains beside the original Qwen3 example so legacy
scripts keep working. ``export_deployment.py`` detects a Qwen2 or Qwen3
checkpoint from ``config.json``; new deployments should invoke this generic
name and request ``--npu-complex-ops`` for non-linear command templates.
"""

from export_deployment import main


if __name__ == "__main__":
    raise SystemExit(main())
