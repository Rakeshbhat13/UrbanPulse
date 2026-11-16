"""Pytest configuration: add project root to sys.path."""

import os
import sys

# Ensure 'src' package is importable from tests/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
