#!/usr/bin/env python3
"""Fit and evaluate a linear regression model with the managed training API."""

import argparse

import oa

SAMPLES = 5
EPOCHS = 50
BATCH_SIZE = 2


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--device", type=int)
	args = parser.parse_args()
	runtime = oa.Runtime(device=args.device) if args.device is not None else oa.Runtime.current()

	x = oa.Matrix.new_from_f32([SAMPLES, 1], [-2.0, -1.0, 0.0, 1.0, 2.0], runtime)
	y = oa.Matrix.new_from_f32([SAMPLES, 1], [-3.0, -1.0, 1.0, 3.0, 5.0], runtime)
	batches = [
		(x.slice(0, start, end), y.slice(0, start, end))
		for start in range(0, SAMPLES, BATCH_SIZE)
		for end in [min(start + BATCH_SIZE, SAMPLES)]
	]

	model = oa.ml.nn.Linear(1, 1, seed=0, runtime=runtime)
	optimizer = oa.ml.AdamW(model.all_parameters(), learning_rate=0.05, epsilon=1e-7, weight_decay=0.0)
	initial = oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse)

	training = oa.ml.Training(optimizer, runtime=runtime)
	training.add_callback(oa.ml.SummaryCallback())
	history = training.fit(model, batches, oa.ml.loss.mse, epochs=EPOCHS)
	evaluation = oa.ml.Training.evaluate(model.forward, batches, oa.ml.loss.mse)

	assert len(history.epochs) == EPOCHS
	assert history.snapshot.step_count == len(batches) * EPOCHS
	assert history.snapshot.total_samples == SAMPLES * EPOCHS
	assert evaluation.samples == SAMPLES
	assert evaluation.loss < initial.loss * 0.01
	predictions = model.forward(x).read_f32()
	assert max(abs(a - b) for a, b in zip(predictions, [-3, -1, 1, 3, 5])) < 0.1

	print(f"loss: {initial.loss:.6f} -> {evaluation.loss:.6f}")
	print(predictions)


if __name__ == "__main__":
	main()
