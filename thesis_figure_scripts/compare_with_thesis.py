"""Pixel comparison of two PDF figures (first page, 150 dpi), e.g. a regenerated figure and the one in the thesis.

    python thesis_figure_scripts/compare_with_thesis.py NEW.pdf THESIS.pdf

Prints the share of pixels that differ by more than 8 of 255 grey levels and the largest difference; 0 and 0 = same picture.
Needs `pdftoppm` (poppler-utils).
"""
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def render(pdf):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "150", "-f", "1", "-l", "1", "-singlefile", "-png", pdf, d + "/p"], check=True)
        return np.asarray(Image.open(d + "/p.png").convert("L")).astype(int)


if __name__ == "__main__":
    a, b = render(sys.argv[1]), render(sys.argv[2])
    if a.shape != b.shape:
        sys.exit(f"different page size: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    print(f"pixels that differ: {(diff > 8).mean():.4%}, largest difference {diff.max()} / 255")
