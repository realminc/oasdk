"""Download and verify the Darknet fixtures used by the object detection tutorial."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile


ASSETS = (
	(
		"https://pjreddie.com/media/files/yolov3-tiny.weights",
		"dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c",
	),
	(
		"https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg",
		"5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866",
	),
)


def sha256(path: Path) -> str:
	with path.open("rb") as file:
		return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(directory: Path, url: str, expected: str) -> None:
	target = directory / url.rsplit("/", 1)[-1]
	if target.is_file() and sha256(target) == expected:
		print(f"Verified cached {target}")
		return

	with tempfile.TemporaryDirectory(dir=directory) as staging:
		partial = Path(staging) / target.name
		subprocess.run(
			["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "120",
			 "--output", str(partial), url],
			check=True,
		)
		if sha256(partial) != expected:
			raise ValueError(f"SHA-256 mismatch for {target.name}")
		partial.replace(target)
	print(f"Downloaded and verified {target}")


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	default = Path(__file__).resolve().parents[2] / "var/tutorials/object_detection"
	parser.add_argument("--output", type=Path, default=default, help="override the shared cache directory")
	args = parser.parse_args()
	try:
		args.output.mkdir(parents=True, exist_ok=True)
		for url, expected in ASSETS:
			fetch(args.output, url, expected)
	except (OSError, ValueError, subprocess.CalledProcessError) as error:
		parser.exit(1, f"Object detection download failed: {error}\n")


if __name__ == "__main__":
	main()
