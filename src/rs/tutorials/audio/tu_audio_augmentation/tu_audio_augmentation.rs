use std::path::PathBuf;

use oa::audio::{
	self, AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform,
	NoiseDistribution, NormalizeAudioConfig,
};
use oa::{Error, Result, Runtime};

fn main() -> Result<()> {
	let mut args = std::env::args_os().skip(1);
	let input = args.next().map_or_else(
		|| PathBuf::from("asset/audio/oaNarration.flac"),
		PathBuf::from,
	);
	let output = args.next().map_or_else(
		|| PathBuf::from("var/tutorials/audio_augmentation/rust"),
		PathBuf::from,
	);
	if args.next().is_some() {
		return Err(Error::invalid_argument(
			"usage: tu_audio_augmentation [input-audio] [output-directory]",
		));
	}
	std::fs::create_dir_all(&output)
		.map_err(|source| Error::io("audio tutorial output directory", source))?;
	let runtime = Runtime::current()?;
	let input = audio::decode_file_on(&runtime, input)?.to_mono()?;
	let input = audio::crop_to(
		&input,
		input.samples().min(input.sample_rate() as usize * 2),
	)?;
	let pipeline = AugmentationPipeline::new([
		Transform::Normalize(NormalizeAudioConfig::default()),
		Transform::RandomGain {
			min_db: -6.,
			max_db: -2.,
		},
		Transform::RandomNoise {
			distribution: NoiseDistribution::Gaussian,
			min_snr_db: 8.,
			max_snr_db: 14.,
		},
		Transform::Clip {
			minimum: -1.,
			maximum: 1.,
		},
	])?;
	let clean = pipeline.prepare(&input, None)?;
	let noisy = pipeline.prepare(
		&input,
		Some(AugmentationSample {
			seed: 42,
			epoch: 0,
			id: 0,
		}),
	)?;
	audio::save_wav_f32(output.join("evaluation.wav"), &clean)?;
	audio::save_wav_f32(output.join("training.wav"), &noisy)?;
	println!(
		"Saved evaluation.wav and training.wav in {}",
		output.display()
	);
	Ok(())
}
