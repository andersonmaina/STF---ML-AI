"""
Strategy Finder - Desktop Application Entry Point.
Run:
    py main.py
or:
    python -m core.cli --help
"""

import os
import sys

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ui.app import main

if __name__ == "__main__":
    main()
