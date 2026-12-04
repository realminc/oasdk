#!/usr/bin/env python3
"""Run the native OA Tiny YOLOv3 example and export the tutorial figures."""

import argparse
from pathlib import Path
import subprocess


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("model", type=Path, help="converted Tiny YOLOv3 .oam model")
	parser.add_argument("image", type=Path, help="input image")
	parser.add_argument("output_dir", type=Path, help="directory for both PNGs")
	parser.add_argument("--binary", type=Path, help="prebuilt tu_object_detection example")
	args = parser.parse_args()

	if args.binary is None:
		manifest = Path(__file__).resolve().parents[5] / "Cargo.toml"
		command = [
			"cargo", "run", "--quiet", "--release", "--manifest-path", str(manifest),
			"--example", "tu_object_detection", "--",
		]
	else:
		command = [str(args.binary.resolve())]
	command.extend(str(path.resolve()) for path in (args.model, args.image, args.output_dir))
	try:
		return subprocess.run(command, check=False).returncode
	except OSError as error:
		parser.exit(1, f"Could not launch the native OA detector: {error}\n")


if __name__ == "__main__":
	raise SystemExit(main())
