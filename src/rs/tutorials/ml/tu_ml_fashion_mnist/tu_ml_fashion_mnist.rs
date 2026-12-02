//! Train and inspect the Fashion-MNIST dense classifier with OA and OADS.

mod plots;

use std::{fs, path::PathBuf, rc::Rc};

use anyhow::{Context, Result, bail, ensure};
use oa::data::{DataLoader, DataLoaderConfig};
use oa::ml::nn::{Flatten, Linear, Relu, Sequential};
use oa::ml::{
	AdamW, CheckpointManager, CheckpointManagerConfig, Module, ProgressBarCallback, SummaryCallback,
	Training, TrainingConfig, TrainingFitOptions, loss,
};
use oa::plot::{Figure, LineStyle};
use oa::{DeviceSelection, Matrix, Runtime};
use oads::image::{FashionMnist, FashionMnistConfig, FashionMnistSplit};
use serde_json::json;

const SIDE: usize = 28;
const PIXELS: usize = SIDE * SIDE;
const CLASSES: [&str; 10] = [
	"T-shirt/top",
	"Trouser",
	"Pullover",
	"Dress",
	"Coat",
	"Sandal",
	"Shirt",
	"Sneaker",
	"Bag",
	"Ankle boot",
];
const BATCH_SIZE: usize = 32;
const TRAIN_COUNT: usize = 55_000;
const SEED: u64 = 42;
type Scores = [f32; CLASSES.len()];

fn argmax(row: &Scores) -> usize {
	let mut best = 0;
	for index in 1..row.len() {
		if row[index] > row[best] {
			best = index;
		}
	}
	best
}

fn load_split(
	runtime: &Runtime,
	split: FashionMnistSplit,
	count: usize,
) -> Result<(Matrix, Vec<usize>)> {
	let data = FashionMnist::decode(&FashionMnistConfig {
		split,
		normalize: true,
		..FashionMnistConfig::default()
	})?;
	let images = data.matrix("images")?;
	let raw_labels = data.matrix("labels")?;
	ensure!(
		images.shape == [count, 1, SIDE, SIDE],
		"unexpected {split:?} image shape"
	);
	ensure!(
		raw_labels.shape == [count],
		"unexpected {split:?} label shape"
	);
	ensure!(
		raw_labels
			.values
			.iter()
			.all(|&value| (0.0..CLASSES.len() as f32).contains(&value) && value.fract() == 0.0),
		"invalid class index in {split:?}",
	);
	let labels = raw_labels
		.values
		.iter()
		.map(|&value| value as usize)
		.collect::<Vec<_>>();
	let mut frequencies = [0; CLASSES.len()];
	for &label in &labels {
		frequencies[label] += 1;
	}
	ensure!(
		frequencies == [count / CLASSES.len(); CLASSES.len()],
		"unexpected {split:?} class frequencies"
	);
	println!(
		"{split:?}: {:?}, {} labels, {:?}",
		images.shape,
		labels.len(),
		&labels[..10]
	);
	Ok((
		Matrix::new_from_f32_on(runtime, [count, PIXELS], &images.values)?,
		labels,
	))
}

fn loader(
	runtime: &Runtime,
	images: Matrix,
	labels: &[usize],
	start: usize,
	shuffle: bool,
) -> Result<DataLoader<'static>> {
	Ok(DataLoader::classification_subset(
		runtime,
		images,
		start,
		labels.iter().map(|&label| label as u32).collect(),
		DataLoaderConfig {
			batch_size: BATCH_SIZE as i32,
			shuffle,
			seed: SEED,
			drop_last: false,
		},
	)?)
}

fn evaluate(
	model: &Sequential,
	batches: &mut DataLoader<'_>,
	labels: &[usize],
) -> Result<(f64, f64, Vec<Scores>)> {
	let _mode = model.scoped_eval();
	let mut probabilities = Vec::with_capacity(labels.len());
	let result = Training::evaluate_prediction_batches(
		batches,
		|batch| {
			let logits = model.forward(batch)?;
			let scores = logits.softmax(-1)?.read_f32()?;
			for row in scores.as_chunks::<{ CLASSES.len() }>().0 {
				if !row.iter().all(|value| (0.0..=1.0).contains(value))
					|| (row.iter().sum::<f32>() - 1.0).abs() > 2e-5
				{
					return Err(oa::Error::invalid_argument(
						"softmax did not return a normalized distribution",
					));
				}
				probabilities.push(*row);
			}
			Ok(logits)
		},
		loss::cross_entropy,
		true,
	)?;
	let host_correct = probabilities
		.iter()
		.zip(labels)
		.filter(|(row, label)| argmax(row) == **label)
		.count();
	let host_loss = -probabilities
		.iter()
		.zip(labels)
		.map(|(row, &label)| f64::from(row[label]).ln())
		.sum::<f64>()
		/ labels.len() as f64;
	ensure!(
		result.summary.samples == labels.len() as u64
			&& probabilities.len() == labels.len()
			&& result.correct == Some(host_correct as u64)
			&& (host_loss - result.summary.loss).abs() <= 2e-5,
		"device metrics disagree with host metrics from the probability rows",
	);
	Ok((
		result.summary.loss,
		result.accuracy().context("missing test accuracy")?,
		probabilities,
	))
}

fn main() -> Result<()> {
	let mut epochs = 10_u64;
	let mut device = None;
	let mut output = PathBuf::from("var/tutorials/fashion_mnist/rust");
	let mut args = std::env::args().skip(1);
	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--epochs" => epochs = args.next().context("missing --epochs value")?.parse()?,
			"--device" => device = Some(args.next().context("missing --device index")?.parse()?),
			"--output" => output = args.next().context("missing --output path")?.into(),
			"--help" | "-h" => {
				println!("Usage: tu_ml_fashion_mnist [--epochs N] [--device INDEX] [--output DIR]");
				return Ok(());
			}
			_ => bail!("unknown option {arg}"),
		}
	}
	ensure!(epochs > 0, "--epochs must be positive");
	fs::create_dir_all(&output)?;
	let runtime = match device {
		Some(index) => Runtime::builder()
			.devices(DeviceSelection::Index(index))
			.build()?,
		None => Runtime::new()?,
	};
	let save = |figure: Figure, name: &str| -> Result<()> {
		let path = output.join(format!("{name}.png"));
		figure.save_to_on(&runtime, path.to_str().context("plot path must be UTF-8")?)?;
		Ok(())
	};

	// 1. Load both official OADS splits as normalized floats.
	let (train, train_classes) = load_split(&runtime, FashionMnistSplit::Train, 60_000)?;
	let (test, test_classes) = load_split(&runtime, FashionMnistSplit::Test, 10_000)?;
	ensure!(
		train_classes[..3] == [9, 0, 0] && test_classes[..2] == [9, 2],
		"unexpected sample order"
	);
	let first = train
		.slice(0, 0, 1)?
		.read_f32()?
		.into_iter()
		.map(|value| (value * 255.0).round())
		.collect::<Vec<_>>();
	ensure!(
		first.contains(&0.0) && first.contains(&255.0),
		"expected the first raw image to span 0 to 255"
	);
	let mut raw_plot = plots::figure("First training image · raw pixel values", 1, 1, 407, 400);
	plots::image_plot(raw_plot.ax(0, 0), &first, true);
	save(raw_plot, "01_raw_image")?;

	// 2. Reconstruct the raw pixel preview and compare it with its normalized values.
	let preview = train.slice(0, 0, 25)?.read_f32()?;
	ensure!(
		first
			.iter()
			.zip(&preview)
			.all(|(&raw, &scaled)| (raw / 255.0 - scaled).abs() <= 1e-7),
		"raw and normalized pixels disagree",
	);
	let mut grid = plots::figure("First 25 training images", 5, 5, 990, 1135);
	for (index, pixels) in preview.as_chunks::<PIXELS>().0.iter().enumerate() {
		let axes = grid.ax(index as i32 / 5, index as i32 % 5);
		plots::image_plot(axes, pixels, false);
		axes.caption(CLASSES[train_classes[index]]);
	}
	save(grid, "02_training_images")?;

	// 3. Build Flatten → Dense(128) → ReLU → Dense(10) with trainable biases.
	let mut model = Sequential::new();
	model.add(Rc::new(Flatten::new(1, -1)))?;
	model.add(Rc::new(Linear::new_with_seed_on(
		&runtime, PIXELS, 128, SEED,
	)?))?;
	model.add(Rc::new(Relu::new()))?;
	model.add(Rc::new(Linear::new_with_seed_on(
		&runtime,
		128,
		CLASSES.len(),
		SEED + 1,
	)?))?;
	let parameters = model.all_parameters()?;
	let parameter_count: usize = parameters
		.iter()
		.map(|parameter| parameter.data().num_elements())
		.sum();
	ensure!(
		parameters.len() == 4 && parameter_count == 101_770,
		"unexpected classifier parameter count"
	);
	let mut optimizer = AdamW::new_with_hyperparameters(parameters, 0.001, 0.9, 0.999, 1e-7, 0.0)?;
	println!("Flatten (784) → Linear (128) → ReLU → Linear (10), {parameter_count} parameters");

	// 4. Select the best validation epoch using only the official training split.
	let mut train_batches = loader(
		&runtime,
		train.clone(),
		&train_classes[..TRAIN_COUNT],
		0,
		true,
	)?;
	let mut validation_batches = loader(
		&runtime,
		train.clone(),
		&train_classes[TRAIN_COUNT..],
		TRAIN_COUNT,
		false,
	)?;
	let mut test_batches = loader(&runtime, test.clone(), &test_classes, 0, false)?;
	let mut evaluate_validation =
		|| Training::evaluate_supervised(&model, &mut validation_batches, loss::cross_entropy, true);
	let mut manager = CheckpointManager::new(
		&runtime,
		CheckpointManagerConfig {
			directory: output.join("checkpoints"),
			model_name: "fashion_mnist".into(),
			metric_name: "val_loss".into(),
			..CheckpointManagerConfig::new()
		},
	)?;
	let mut summary = SummaryCallback::new();
	let mut progress = ProgressBarCallback::default();
	let mut training = Training::new(&runtime, &mut optimizer, TrainingConfig::new())?;
	training.add_callback(&mut progress);
	training.add_callback(&mut summary);
	let history = training.fit_with_options(
		&model,
		&mut train_batches,
		epochs,
		loss::cross_entropy,
		TrainingFitOptions {
			categorical_accuracy: true,
			validation: Some(&mut evaluate_validation),
			checkpoint: Some((&mut manager, &model)),
			..TrainingFitOptions::new()
		},
	)?;
	let best_epoch = history
		.best_epoch
		.context("missing best validation checkpoint")?;
	let history_rows = history.epochs.iter().map(|row| -> Result<_> {
		let validation = row.validation.context("missing validation history")?;
		let accuracy = row.metrics.iter().find(|(name, _)| name == "accuracy")
			.context("missing training accuracy")?.1;
		ensure!(row.samples == TRAIN_COUNT as u64
			&& validation.summary.samples == (train_classes.len() - TRAIN_COUNT) as u64
			&& row.loss.is_finite() && validation.summary.loss.is_finite());
		Ok(json!({"epoch": row.epoch, "loss": row.loss, "accuracy": accuracy,
			"val_loss": validation.summary.loss, "val_accuracy": validation.accuracy().context("missing validation accuracy")?}))
	}).collect::<Result<Vec<_>>>()?;
	let mut plot = plots::figure("Training history", 1, 2, 840, 300);
	let x = history
		.epochs
		.iter()
		.map(|epoch| epoch.epoch as f32)
		.collect::<Vec<_>>();
	for (column, (title, key)) in [("Loss", "loss"), ("Accuracy", "accuracy")]
		.into_iter()
		.enumerate()
	{
		let axes = plot.ax(0, column as i32);
		axes.title(title);
		axes.x_label("Epoch");
		let y = history_rows
			.iter()
			.map(|row| row[key].as_f64().expect("numeric metric") as f32)
			.collect::<Vec<_>>();
		axes.plot_xy(&x, &y, LineStyle::default());
	}
	save(plot, "03_training_history")?;
	let (test_loss, test_accuracy, probabilities) =
		evaluate(&model, &mut test_batches, &test_classes)?;
	println!(
		"Best validation epoch {best_epoch} · test loss={test_loss:.5} accuracy={:.2}%",
		100.0 * test_accuracy
	);

	// 5. Inspect test probabilities. Captions show predicted class, confidence, and truth.
	println!(
		"test[0]: {:?} → {} ({})",
		probabilities[0],
		CLASSES[argmax(&probabilities[0])],
		CLASSES[test_classes[0]]
	);
	let preview = test.slice(0, 0, 15)?.read_f32()?;
	for index in [0, 12] {
		save(
			plots::prediction_grid(
				&preview,
				&test_classes,
				&probabilities,
				&[index],
				1,
				&format!("Test image {index}"),
			),
			&format!("04_prediction_{index:02}"),
		)?;
	}
	save(
		plots::prediction_grid(
			&preview,
			&test_classes,
			&probabilities,
			&(0..15).collect::<Vec<_>>(),
			3,
			"First 15 test predictions",
		),
		"05_prediction_grid",
	)?;

	// A fixed preview can contain only correct predictions. Show the most confident error too.
	let error = probabilities
		.iter()
		.zip(&test_classes)
		.enumerate()
		.filter_map(|(index, (row, &label))| {
			let predicted = argmax(row);
			(predicted != label).then_some((index, row[predicted]))
		})
		.max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
	if let Some((index, _)) = error {
		let pixels = test.slice(0, index as i64, index as i64 + 1)?.read_f32()?;
		save(
			plots::prediction_grid(
				&pixels,
				&test_classes[index..index + 1],
				&probabilities[index..index + 1],
				&[0],
				1,
				&format!("Most confident error · test image {index}"),
			),
			"05_confident_error",
		)?;
	}

	// 6. Insert an explicit batch axis and predict test image 1 on its own.
	let image = test.slice(0, 1, 2)?.reshape([SIDE, SIDE])?;
	let single = image.reshape([1, SIDE, SIDE])?;
	let single_scores: Scores = model
		.forward(&single)?
		.softmax(-1)?
		.read_f32()?
		.try_into()
		.map_err(|_| anyhow::anyhow!("unexpected singleton softmax shape"))?;
	ensure!(
		single_scores
			.iter()
			.zip(probabilities[1])
			.all(|(&a, b)| (a - b).abs() <= 2e-5),
		"singleton prediction disagrees with batched test row 1",
	);
	println!(
		"test[1]: {:?} → {:?} → {}",
		image.shape(),
		single.shape(),
		CLASSES[argmax(&single_scores)]
	);
	let mut plot = plots::figure("Single image · test image 1", 1, 1, 1100, 330);
	plots::probability_plot(plot.ax(0, 0), &single_scores, test_classes[1], true);
	save(plot, "06_single_image")?;

	let results = json!({
		"class_names": CLASSES, "parameter_count": parameter_count, "batch_size": BATCH_SIZE,
		"optimizer_steps": history.snapshot.step_count(), "restored_steps": optimizer.step_count(),
		"train_samples": TRAIN_COUNT, "validation_samples": train_classes.len() - TRAIN_COUNT,
		"best_epoch": best_epoch, "history": history_rows, "test_loss": test_loss,
		"test_accuracy": test_accuracy, "test_labels": test_classes, "probabilities": probabilities,
		"single_probabilities": single_scores,
	});
	fs::write(output.join("results.json"), serde_json::to_vec(&results)?)?;
	println!("Wrote plots and results to {}", output.display());
	if epochs == 10 {
		let first_loss = history.epochs[0].loss;
		let last_loss = history.epochs[9].loss;
		ensure!(
			last_loss < first_loss && test_accuracy >= 0.85 && test_loss < 0.6,
			"the 10-epoch run missed the Fashion-MNIST convergence gate"
		);
	}
	Ok(())
}
