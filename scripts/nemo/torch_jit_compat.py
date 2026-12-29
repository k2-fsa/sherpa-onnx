#!/usr/bin/env python3
# Copyright      2026  Xiaomi Corp.        (authors: Fangjun Kuang)

"""Compatibility helpers for NeMo exporters using TorchScript decorators."""


def restore_torch_jit_script(torch):
    """Restore torch.jit.script when a Torch release moves it internally."""
    if hasattr(torch.jit, "script"):
        return

    from torch.jit._script import script

    torch.jit.script = script
