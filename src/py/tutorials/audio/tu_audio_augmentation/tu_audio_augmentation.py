"""Compare evaluation and training audio with one native OA pipeline."""

import argparse
from pathlib import Path

import oa


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("input", type=Path, nargs="?", default=Path("asset/audio/oaNarration.flac"))
	parser.add_argument("output", type=Path, nargs="?", default=Path("var/tutorials/audio_augmentation/python"))
	args = parser.parse_args()
	args.output.mkdir(parents=True, exist_ok=True)
	runtime = oa.Runtime.current()
	source = oa.audio.decode_file(str(args.input), runtime).to_mono()
	source = oa.audio.crop_to(source, min(source.samples, source.sample_rate * 2))
	pipeline = oa.audio.Sequential([
		oa.audio.Normalize(-3.0),
		oa.audio.RandomGain(-6.0, -2.0),
		oa.audio.RandomNoise(8.0, 14.0),
		oa.audio.Clip(-1.0, 1.0),
	])
	clean = pipeline(source)
	noisy = pipeline(source, key=(42, 0, 0))
	oa.audio.save_wav_f32(str(args.output / "evaluation.wav"), clean)
	oa.audio.save_wav_f32(str(args.output / "training.wav"), noisy)
	print(f"Saved evaluation.wav and training.wav in {args.output}")


if __name__ == "__main__":
	main()
