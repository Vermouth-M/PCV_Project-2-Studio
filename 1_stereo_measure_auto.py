"""Explicit entry point for the automatic stereo measurement pipeline."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("1_stereo_measure.py")), run_name="__main__")
