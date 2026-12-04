use oa::ml::{AdamW, GradientTape, Module};
use oa::{Matrix, Result, Runtime};
use oasdk::ml::nn::YoloV3Tiny;

#[test]
#[ignore = "requires a Vulkan device and the converted checkpoint in OA_YOLO_MODEL"]
fn yolo_transfer_enables_only_the_selected_parameters() -> Result<()> {
	let runtime = Runtime::current()?;
	let path = std::env::var_os("OA_YOLO_MODEL").expect("set OA_YOLO_MODEL to yolov3-tiny.oam");
	let source = YoloV3Tiny::load_model_on(&runtime, path)?;
	let model = source.with_new_heads_on(&runtime, 2, 42)?;
	let input = Matrix::new_from_f32_on(&runtime, [1, 3, 416, 416], &vec![0.4; 3 * 416 * 416])?;
	let named = model.all_named_parameters()?;
	let last_backbone = named
		.iter()
		.find(|entry| entry.path() == "backbone_6_conv.weight")
		.expect("last backbone weight")
		.parameter();
	let head = named
		.iter()
		.find(|entry| entry.path() == "coarse_output_conv.weight")
		.expect("coarse output weight")
		.parameter();
	let head_before = head.data().read_f32()?;
	let backbone_before = last_backbone.data().read_f32()?;
	let stats_before = model.all_named_buffers()?[0].data().read_f32()?;
	assert_eq!(
		named
			.iter()
			.filter(|entry| entry.parameter().requires_grad())
			.count(),
		4
	);

	let step = |learning_rate| -> Result<()> {
		let mut optimizer = AdamW::new(
			model
				.all_parameters()?
				.into_iter()
				.filter(|parameter| parameter.requires_grad()),
			learning_rate,
		)?;
		let tape = GradientTape::new();
		let logits = model.forward(&input)?;
		assert_eq!(logits.shape(), [1, 21 * (13 * 13 + 26 * 26)]);
		let target =
			Matrix::new_from_f32_on(&runtime, logits.shape(), &vec![0.; logits.num_elements()])?;
		let loss = oa::ml::loss::mse(&logits, &target)?;
		tape.backward(&loss)?;
		optimizer.step()
	};
	step(1e-3)?;
	assert_ne!(head.data().read_f32()?, head_before);
	assert_eq!(last_backbone.data().read_f32()?, backbone_before);

	model.fine_tune_last_backbone()?;
	assert_eq!(
		named
			.iter()
			.filter(|entry| entry.parameter().requires_grad())
			.count(),
		8
	);
	step(1e-4)?;
	assert_ne!(last_backbone.data().read_f32()?, backbone_before);
	assert_eq!(
		model.all_named_buffers()?[0].data().read_f32()?,
		stats_before
	);
	Ok(())
}
