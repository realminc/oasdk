# Augment audio clips in Rust

Compose audio preprocessing the same way as image preprocessing. Use one
pipeline to prepare deterministic evaluation audio and keyed training views.

## Run in Rust

From the OASDK root:

```sh
cargo run --release --example tu_audio_augmentation
```

Pass an input audio file and an output directory to override the defaults.

## 1. Decode and inspect the source

The example uses the SDK narration clip. OA decodes it to FP32 audio, mixes
it to mono, and takes up to the first two seconds. The sample rate and clip
length are carried through the augmentation pipeline.

## 2. Compose the stages

```rust
let pipeline = AugmentationPipeline::new([
    Transform::Normalize(NormalizeAudioConfig::default()),
    Transform::RandomGain { min_db: -6.0, max_db: -2.0 },
    Transform::RandomNoise {
        distribution: NoiseDistribution::Gaussian,
        min_snr_db: 8.0,
        max_snr_db: 14.0,
    },
    Transform::Clip { minimum: -1.0, maximum: 1.0 },
])?;
let evaluation = pipeline.prepare(&input, None)?;
let training = pipeline.prepare(&input, Some(AugmentationSample { seed: 42, epoch: 0, id: 0 }))?;
```

Both paths normalize the peak to −3 dBFS and clamp samples to the WAV range.
Training also draws a gain between −6 and −2 dB and mixes Gaussian noise at
an SNR between 8 and 14 dB. The key is the run seed, epoch, and stable clip ID.
For fixed input and an eager run, it gives reproducible audio regardless of
iteration order. Captured noise uses OA's Philox replay counter.

OA runs noise generation, RMS measurement, mixing, and clipping on the
device. The host chooses the gain and SNR scalars. Exporting WAV is the
explicit sample readback.

## 3. Listen to the two outputs

- [Evaluation clip](asset/evaluation.wav)
- [Training clip](asset/training.wav)

Use the evaluation path for validation and inference. For training, advance
the epoch key for fresh augmentation and keep each clip paired with its
original label.
