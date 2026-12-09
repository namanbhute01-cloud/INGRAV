"""INGRAV reusable camera-analytics platform.

Layers (lower layers never import higher ones):

- ``contracts``  pure shared types, geometry, clocks and protocols
- ``runtime``    configuration, logging, bus, pipeline workers
- ``foundation`` Module 01 video source, Module 02 detection, Module 03 storage
- ``capabilities`` optional generic capabilities (tracking, ANPR)
- ``usecases``   use-case records, rules and export templates
- ``apps``       the web app and command-line entry points
"""

from __future__ import annotations

__version__ = "0.2.0"

__all__ = ["__version__"]
