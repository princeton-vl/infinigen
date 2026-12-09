# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import argparse
import logging
from pathlib import Path

from . import add_physics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add UsdPhysics colliders, rigid bodies and a physics scene."
    )
    parser.add_argument("usd_file", type=Path)
    parser.add_argument("--out", type=Path, help="write here instead of over usd_file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    add_physics(args.usd_file, args.out)


if __name__ == "__main__":
    main()
