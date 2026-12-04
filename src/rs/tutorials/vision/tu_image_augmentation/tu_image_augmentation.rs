//! Dataset-backed augmentation and image classification with OA and OADS.
use std::{path::PathBuf, rc::Rc};

use anyhow::{Context, Result, ensure};
use oa::image::{
	AugmentationPipeline, AugmentationSample, AugmentationTransform as Transform, InterpolationMode,
};
use oa::ml::nn::{Conv2d, Flatten, Linear, MaxPool2d, Relu, Sequential};
use oa::ml::{Adam, GradientTape, Module, loss};
use oa::{Image, ImageFormat, ImageLayout, Matrix, Runtime, image, matrix};
use oads::image::{NAMES, OxfordFlowers102, OxfordFlowers102Config, OxfordFlowers102Split};

const SIDE: u32 = 48;
const BATCH: usize = 16;
const SEED: u64 = 42;

fn resize_recipe(side: u32) -> oa::Result<AugmentationPipeline> {
	AugmentationPipeline::new([Transform::Resize {
		width: side,
		height: side,
		interpolation: InterpolationMode::Bilinear,
	}])
}

fn augmentation_recipe() -> oa::Result<AugmentationPipeline> {
	AugmentationPipeline::new([
		Transform::RandomFlip {
			horizontal: 0.5,
			vertical: 0.5,
		},
		Transform::RandomRotation { turns: 0.2 },
	])
}

struct Split {
	paths: Vec<PathBuf>,
	labels: Vec<u32>,
}

impl Split {
	fn load(split: OxfordFlowers102Split) -> Result<Self> {
		// OADS owns downloading and indexing. Decode on this SDK's OA runtime.
		let data = OxfordFlowers102::decode(&OxfordFlowers102Config {
			split,
			..Default::default()
		})?;
		let raw = &data.matrix("labels")?.values;
		ensure!(
			raw
				.iter()
				.all(|v| v.fract() == 0. && (0. ..NAMES.len() as f32).contains(v)),
			"invalid flower class"
		);
		let cache = oads::data_root()?.join("oxford_flowers102/2.0.0/extracted");
		let paths: Vec<_> = data
			.text
			.as_deref()
			.context("missing flower paths")?
			.lines()
			.map(|name| cache.join(name))
			.collect();
		ensure!(
			paths.len() == raw.len() && !paths.is_empty(),
			"invalid flower split"
		);
		Ok(Self {
			paths,
			labels: raw.iter().map(|&v| v as u32).collect(),
		})
	}

	fn image(&self, runtime: &Runtime, index: usize) -> oa::Result<Image> {
		image::decode_file_on(runtime, &self.paths[index], ImageFormat::Rgb)
	}
}

fn preview(input: &Image, output: &std::path::Path) -> Result<()> {
	let source = resize_recipe(180)?.prepare_batch(input, None)?;
	let copies = Image::new(
		matrix::concat(&[(); 8].map(|()| source.as_matrix().clone()), 0)?,
		ImageLayout::Nchw,
		ImageFormat::Rgb,
	)?;
	let keys = std::array::from_fn::<_, 8, _>(|id| AugmentationSample {
		seed: SEED,
		epoch: 0,
		id: id as u64,
	});
	let augmented = augmentation_recipe()?.prepare_batch(&copies, Some(&keys))?;
	let mut tiles = vec![source.as_matrix().clone()];
	for row in 0..8 {
		tiles.push(matrix::slice(augmented.as_matrix(), 0, row, row + 1)?);
	}
	write_grid(&tiles, output)?;

	let direct = [
		source.clone(),
		source.flip(true, false)?,
		source
			.grayscale()?
			.cvt_color(image::ColorConversion::GrayToRgb)?,
		source.brightness_contrast(0.1, 1.)?,
		source
			.center_crop(120, 120)?
			.resize(180, 180, InterpolationMode::Bilinear)?,
		source.rotate(90)?,
	];
	write_grid(
		&direct.map(Image::into_matrix),
		&output.with_file_name("image-operations.png"),
	)
}

fn write_grid(tiles: &[Matrix], output: &std::path::Path) -> Result<()> {
	let rows = tiles
		.chunks_exact(3)
		.map(|tiles| matrix::concat(tiles, 3))
		.collect::<oa::Result<Vec<_>>>()?;
	let grid = Image::new(
		matrix::concat(&rows, 2)?,
		ImageLayout::Nchw,
		ImageFormat::Rgb,
	)?;
	image::save_file(output, &grid, 90)?;
	Ok(())
}

fn classifier(runtime: &Runtime) -> oa::Result<Sequential> {
	let mut model = Sequential::new();
	let channels = [3, 8, 16, 32];
	for (index, pair) in channels.windows(2).enumerate() {
		model.add(Rc::new(Conv2d::new_with_seed_on(
			runtime,
			pair[0],
			pair[1],
			3,
			1,
			1,
			1,
			SEED + index as u64,
		)?))?;
		model.add(Rc::new(Relu::new()))?;
		model.add(Rc::new(MaxPool2d::new(2)?))?;
	}
	model.add(Rc::new(Flatten::new(1, -1)))?;
	model.add(Rc::new(Linear::new_with_seed_on(
		runtime,
		32 * 6 * 6,
		64,
		45,
	)?))?;
	model.add(Rc::new(Relu::new()))?;
	model.add(Rc::new(Linear::new_with_seed_on(
		runtime,
		64,
		NAMES.len(),
		46,
	)?))?;
	Ok(model)
}

fn run_split(
	runtime: &Runtime,
	model: &Sequential,
	split: &Split,
	recipe: &AugmentationPipeline,
	limit: usize,
	training: Option<(u64, &mut Adam)>,
) -> Result<(f64, f64)> {
	let resize = resize_recipe(SIDE)?;
	let mut training = training;
	let count = limit.min(split.paths.len());
	let mut correct = 0;
	let mut loss_total = 0.;
	for rows in (0..count).collect::<Vec<_>>().chunks(BATCH) {
		let mut images = Vec::with_capacity(rows.len());
		let mut labels = Vec::with_capacity(rows.len());
		let mut keys = Vec::with_capacity(rows.len());
		for &row in rows {
			// A coprime stride walks the official 1,020 training rows exactly once.
			let index = training.as_ref().map_or(row, |(epoch, _)| {
				(row * 37 + (*epoch as usize % 1020) * 23) % split.paths.len()
			});
			if let Some((epoch, _)) = training.as_ref() {
				keys.push(AugmentationSample {
					seed: SEED,
					epoch: *epoch,
					id: index as u64,
				});
			}
			let image = split.image(runtime, index)?;
			images.push(resize.prepare_batch(&image, None)?.into_matrix());
			labels.push(split.labels[index]);
		}
		let input = Image::new(
			matrix::concat(&images, 0)?,
			ImageLayout::Nchw,
			ImageFormat::Rgb,
		)?;
		let input = recipe
			.prepare_batch(&input, training.as_ref().map(|_| keys.as_slice()))?
			.into_matrix();
		let targets = Matrix::new_from_slice_on(runtime, [labels.len()], &labels)?;
		let tape = training.as_ref().map(|_| GradientTape::new());
		let logits = model.forward(&input)?;
		let error = loss::cross_entropy(&logits, &targets)?;
		if let (Some(tape), Some((_, optimizer))) = (tape, &mut training) {
			tape.backward(&error)?;
			optimizer.step()?;
			optimizer.zero_grad();
		}
		loss_total += f64::from(error.read_f32()?[0]) * labels.len() as f64;
		let values = logits.read_f32()?;
		correct += values
			.chunks_exact(NAMES.len())
			.zip(labels)
			.filter(|(scores, label)| {
				let predicted =
					scores.iter().enumerate().fold(
						0,
						|best, (index, score)| if *score > scores[best] { index } else { best },
					);
				predicted == *label as usize
			})
			.count();
	}
	Ok((loss_total / count as f64, correct as f64 / count as f64))
}

fn main() -> Result<()> {
	let args: Vec<_> = std::env::args_os().skip(1).collect();
	ensure!(
		args.len() <= 3,
		"usage: tu_image_augmentation [output-dir] [epochs] [limit-per-split]"
	);
	let output = args.first().map_or_else(
		|| PathBuf::from("var/tutorials/image_augmentation/rust"),
		PathBuf::from,
	);
	let epochs: u64 = args
		.get(1)
		.map(|arg| arg.to_string_lossy().parse())
		.transpose()?
		.unwrap_or(5);
	let limit: usize = args
		.get(2)
		.map(|arg| arg.to_string_lossy().parse())
		.transpose()?
		.unwrap_or(usize::MAX);
	ensure!(limit > 0, "limit must be positive");
	std::fs::create_dir_all(&output)?;
	let runtime = Runtime::current()?;
	let train = Split::load(OxfordFlowers102Split::Train)?;
	ensure!(
		train.paths.len() == 1020,
		"unexpected Oxford Flowers train split"
	);
	let first = train.image(&runtime, 0)?;
	println!(
		"Oxford Flowers 102: {} train images · preview {}",
		train.paths.len(),
		NAMES[train.labels[0] as usize]
	);
	preview(&first, &output.join("augmentation.png"))?;
	if epochs == 0 {
		return Ok(());
	}
	let validation = Split::load(OxfordFlowers102Split::Validation)?;
	let test = Split::load(OxfordFlowers102Split::Test)?;
	let recipe = augmentation_recipe()?;
	let model = classifier(&runtime)?;
	let mut optimizer = Adam::new(model.all_parameters()?, 1e-3)?;
	for epoch in 0..epochs {
		model.train(true);
		let (loss, accuracy) = run_split(
			&runtime,
			&model,
			&train,
			&recipe,
			limit,
			Some((epoch, &mut optimizer)),
		)?;
		model.eval();
		let (val_loss, val_accuracy) = run_split(&runtime, &model, &validation, &recipe, limit, None)?;
		println!(
			"epoch {}: train loss {:.4} accuracy {:.2}% · validation loss {:.4} accuracy {:.2}%",
			epoch + 1,
			loss,
			100. * accuracy,
			val_loss,
			100. * val_accuracy
		);
	}
	let (loss, accuracy) = run_split(&runtime, &model, &test, &recipe, limit, None)?;
	println!("test loss {:.4} accuracy {:.2}%", loss, 100. * accuracy);
	Ok(())
}
