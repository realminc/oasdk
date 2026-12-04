"""Dataset-backed augmentation and image classification with OA and OADS."""

import argparse
from pathlib import Path

import oa
from oads import OxfordFlowers102

SEED, SIDE, BATCH = 42, 48, 16


def resize_recipe(side):
	return oa.image.Sequential([oa.image.Resize(side, side)])


def augmentation_recipe():
	return oa.image.Sequential([
		oa.image.RandomFlip(0.5, 0.5),
		oa.image.RandomRotation(0.2),
	])


def preview(image, output):
	source = resize_recipe(180)(image)
	copies = oa.Image.new_from_matrix(oa.matrix.concat([source.as_matrix()] * 8, 0), "nchw", "rgb")
	keys = [(SEED, 0, index) for index in range(8)]
	augmented = augmentation_recipe()(copies, keys=keys).as_matrix()
	tiles = [source.as_matrix()] + [augmented.slice(0, index, index + 1) for index in range(8)]
	write_grid(tiles, output)

	direct = (
		source, source.flip(True, False), source.grayscale().cvt_color("gray_to_rgb"),
		source.brightness_contrast(0.1, 1.0), source.center_crop(120, 120).resize(180, 180),
		source.rotate(90),
	)
	write_grid([view.as_matrix() for view in direct], output.with_name("image-operations.png"))


def write_grid(tiles, output):
	rows = [oa.matrix.concat(tiles[index:index + 3], 3) for index in range(0, len(tiles), 3)]
	grid = oa.Image.new_from_matrix(oa.matrix.concat(rows, 2), "nchw", "rgb")
	oa.image.save_file(str(output), grid)


class Classifier:
	def __init__(self, runtime, classes):
		self.layers, self.trainable = [], []
		channels = (3, 8, 16, 32)
		for index, (incoming, outgoing) in enumerate(zip(channels, channels[1:])):
			conv = oa.ml.nn.Conv2d(incoming, outgoing, 3, padding=1, seed=SEED + index, runtime=runtime)
			self.trainable.append(conv)
			self.layers.extend((conv, oa.ml.nn.Relu(), oa.ml.nn.MaxPool2d(2)))
		hidden = oa.ml.nn.Linear(32 * 6 * 6, 64, seed=45, runtime=runtime)
		output = oa.ml.nn.Linear(64, classes, seed=46, runtime=runtime)
		self.trainable.extend((hidden, output))
		self.layers.extend((oa.ml.nn.Flatten(), hidden, oa.ml.nn.Relu(), output))

	def forward(self, image):
		for layer in self.layers:
			image = layer.forward(image)
		return image

	def parameters(self):
		return [parameter for layer in self.trainable for parameter in layer.all_parameters()]


def run_split(runtime, model, split, augment, limit, epoch=None, optimizer=None):
	resize = resize_recipe(SIDE)
	classes = len(split.classes)
	count = min(limit, len(split)) if limit is not None else len(split)
	total_loss, correct = 0.0, 0
	for start in range(0, count, BATCH):
		images, labels, keys = [], [], []
		for row in range(start, min(start + BATCH, count)):
			index = row if epoch is None else (row * 37 + (epoch % 1020) * 23) % len(split)
			if epoch is not None:
				keys.append((SEED, epoch, index))
			images.append(resize(split.image(index)).as_matrix())
			labels.append(split.label(index))
		batch = oa.Image.new_from_matrix(oa.matrix.concat(images, 0), "nchw", "rgb")
		inputs = augment(batch, keys=keys if epoch is not None else None).as_matrix()
		targets = oa.Matrix.new_from_u32([len(labels)], labels, runtime)
		if optimizer is None:
			logits = model.forward(inputs)
			loss = oa.ml.loss.cross_entropy(logits, targets)
		else:
			with oa.ml.GradientTape() as tape:
				logits = model.forward(inputs)
				loss = oa.ml.loss.cross_entropy(logits, targets)
				tape.backward(loss)
			optimizer.step()
			optimizer.zero_grad()
		total_loss += loss.read_f32()[0] * len(labels)
		scores = logits.read_f32()
		for row, label in enumerate(labels):
			values = scores[row * classes:(row + 1) * classes]
			correct += max(range(classes), key=values.__getitem__) == label
	return total_loss / count, correct / count


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("output", type=Path, nargs="?", default=Path("var/tutorials/image_augmentation/python"))
	parser.add_argument("epochs", type=int, nargs="?", default=5)
	parser.add_argument("limit", type=int, nargs="?")
	args = parser.parse_args()
	if args.epochs < 0 or (args.limit is not None and args.limit < 1):
		parser.error("epochs must be nonnegative and limit must be positive")
	args.output.mkdir(parents=True, exist_ok=True)
	runtime = oa.Runtime.current()
	train = OxfordFlowers102.load(runtime, split="train", progress=False)
	if len(train) != 1020 or len(train.classes) != 102:
		raise ValueError("unexpected Oxford Flowers train split")
	print(f"Oxford Flowers 102: {len(train)} train images · preview {train.classes[train.label(0)]}", flush=True)
	preview(train.image(0), args.output / "augmentation.png")
	if args.epochs == 0:
		return

	validation = OxfordFlowers102.load(runtime, split="validation", progress=False)
	test = OxfordFlowers102.load(runtime, split="test", progress=False)
	augment = augmentation_recipe()
	model = Classifier(runtime, len(train.classes))
	optimizer = oa.ml.Adam(model.parameters(), 1e-3)
	for epoch in range(args.epochs):
		loss, accuracy = run_split(runtime, model, train, augment, args.limit, epoch, optimizer)
		val_loss, val_accuracy = run_split(runtime, model, validation, augment, args.limit)
		print(f"epoch {epoch + 1}: train loss {loss:.4f} accuracy {accuracy:.2%} · validation loss {val_loss:.4f} accuracy {val_accuracy:.2%}", flush=True)
	loss, accuracy = run_split(runtime, model, test, augment, args.limit)
	print(f"test loss {loss:.4f} accuracy {accuracy:.2%}")


if __name__ == "__main__":
	main()
