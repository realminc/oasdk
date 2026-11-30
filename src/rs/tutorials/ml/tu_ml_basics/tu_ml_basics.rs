//! Fit and evaluate a linear regression model with the managed training API.

use anyhow::{Result, ensure};
use oa::data::{DataLoader, DataLoaderConfig, MatrixDataset};
use oa::ml::{AdamW, Module, SummaryCallback, Training, TrainingConfig, loss, nn::Linear};
use oa::{DeviceSelection, Matrix, Runtime};

const SAMPLES: usize = 5;
const EPOCHS: u64 = 50;
const BATCH_SIZE: i32 = 2;

fn main() -> Result<()> {
	let mut args = std::env::args().skip(1);
	let runtime = match (args.next().as_deref(), args.next(), args.next()) {
		(None, None, None) => Runtime::current()?,
		(Some("--device"), Some(index), None) => Runtime::builder()
			.devices(DeviceSelection::Index(index.parse()?))
			.build()?,
		_ => anyhow::bail!("usage: tu_ml_basics [--device INDEX]"),
	};
	let x = Matrix::new_from_slice_on(&runtime, [SAMPLES, 1], &[-2.0, -1.0, 0.0, 1.0, 2.0])?;
	let y = Matrix::new_from_slice_on(&runtime, [SAMPLES], &[-3.0, -1.0, 1.0, 3.0, 5.0])?;
	let dataset = MatrixDataset::new(x, y)?;
	let mut loader = DataLoader::new(
		&dataset,
		DataLoaderConfig {
			batch_size: BATCH_SIZE,
			shuffle: false,
			..Default::default()
		},
	)?;

	let model = Linear::new_with_seed_on(&runtime, 1, 1, 0)?;
	let mut optimizer =
		AdamW::new_with_hyperparameters(model.all_parameters()?, 0.05, 0.9, 0.999, 1e-7, 0.0)?;
	let initial = Training::evaluate(&model, &mut loader, loss::mse)?;

	let mut summary = SummaryCallback::new();
	let mut training = Training::new(&runtime, &mut optimizer, TrainingConfig::new())?;
	training.add_callback(&mut summary);
	let history = training.fit(&model, &mut loader, EPOCHS, loss::mse)?;
	let evaluation = Training::evaluate(&model, &mut loader, loss::mse)?;

	ensure!(history.epochs.len() == EPOCHS as usize);
	ensure!(history.snapshot.step_count() == 3 * EPOCHS);
	ensure!(history.snapshot.total_samples() == SAMPLES as u64 * EPOCHS);
	ensure!(evaluation.samples == SAMPLES as u64);
	ensure!(evaluation.loss < initial.loss * 0.01);
	let predictions = model.forward(dataset.x())?.read_f32()?;
	ensure!(
		predictions
			.iter()
			.zip([-3.0, -1.0, 1.0, 3.0, 5.0])
			.all(|(&prediction, target)| (prediction - target).abs() < 0.1)
	);

	println!("loss: {:.6} -> {:.6}", initial.loss, evaluation.loss);
	println!("{predictions:?}");
	Ok(())
}
