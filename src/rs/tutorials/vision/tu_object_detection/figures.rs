use std::path::Path;

use oa::plot::{BarStyle, Figure, FigureConfig, Theme};
use oa::ui::{CvBbox, CvBboxesConfig, CvFrame, UiStyle};
use oa::{Error, Result, Runtime, render};

const CLASS_NAMES: &str = include_str!("coco.names");

pub(super) struct Detection {
	pub class: i32,
	pub score: f32,
	pub bounds: [f32; 4],
}

pub(super) fn save(
	runtime: &Runtime,
	input: &Path,
	dir: &Path,
	detections: &[Detection],
) -> Result<()> {
	let names: Vec<_> = CLASS_NAMES.lines().collect();
	let palette = UiStyle::default().data_palette;
	std::fs::create_dir_all(dir).map_err(|source| Error::io("figure directory", source))?;
	let base = render::texture_from_file_on(runtime, input)?;
	let mut frame = CvFrame {
		base: Some(&base),
		w: i32::try_from(base.width()).map_err(|_| Error::out_of_range("image width"))?,
		h: i32::try_from(base.height()).map_err(|_| Error::out_of_range("image height"))?,
		..CvFrame::default()
	};

	// Multiple class scores can survive NMS for one box. Give that box one
	// label so the scores don't overwrite each other in the image.
	let mut regions: Vec<([f32; 4], CvBbox)> = Vec::new();
	for det in detections {
		let [left, top, right, bottom] = det.bounds;
		let label = format!("{} {:.0}%", names[det.class as usize], det.score * 100.);
		if right - left < 1. || bottom - top < 1. {
			continue;
		}
		if let Some((_, region)) = regions.iter_mut().find(|(bounds, _)| *bounds == det.bounds) {
			region.label.push_str(" / ");
			region.label.push_str(&label);
		} else {
			regions.push((
				det.bounds,
				CvBbox {
					x: left,
					y: top,
					w: right - left,
					h: bottom - top,
					class_id: det.class,
					label,
					..CvBbox::default()
				},
			));
		}
	}
	for (index, (_, region)) in regions.into_iter().enumerate() {
		frame.add_bboxes(
			vec![region],
			&CvBboxesConfig {
				color: palette[index % palette.len()],
				line_width: 3.,
				label_scale: 2,
				show_scores: false,
				..CvBboxesConfig::default()
			},
		);
	}
	render::save_texture_file(&frame.render_on(runtime)?, dir.join("detections.png"), 90)?;

	let mut figure = Figure::new(FigureConfig {
		title: "Tiny YOLOv3 detection confidence".into(),
		width: 900,
		height: 440,
		theme: Theme::Dark,
		..FigureConfig::default()
	});
	let ax = figure.ax(0, 0);
	if detections.is_empty() {
		ax.title("No detections above the score threshold");
	}
	let scores: Vec<_> = detections.iter().map(|det| det.score).collect();
	let labels: Vec<_> = detections
		.iter()
		.map(|det| names[det.class as usize])
		.collect();
	ax.bar(
		&scores,
		BarStyle {
			color: palette[0],
			..BarStyle::default()
		},
	);
	ax.categories(&labels);
	ax.y_label("Confidence");
	ax.limits(-0.5, scores.len().max(1) as f32 - 0.5, 0., 1.);
	ax.grid(true);
	ax.legend(false);
	let path = dir.join("confidence.png");
	let path = path
		.to_str()
		.ok_or_else(|| Error::invalid_argument("figure path must be UTF-8"))?;
	figure.save_to_on(runtime, path)?;
	println!(
		"Saved detections.png and confidence.png in {}",
		dir.display()
	);
	Ok(())
}
