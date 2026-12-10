"""Canonical frame contract.

The implementation lives in :mod:`ingrav.contracts.frames`; this module is the
target-name import surface used by new module code.
"""

from __future__ import annotations

from ingrav.contracts.frames import FrameImage, FramePacket, MaskImage

__all__ = ["FrameImage", "FramePacket", "MaskImage"]
