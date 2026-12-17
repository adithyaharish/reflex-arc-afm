#!/usr/bin/env python3
"""Short command for the integrated P5 operator."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from p5_force_spectroscopy import main

if __name__ == "__main__":
    raise SystemExit(main())
