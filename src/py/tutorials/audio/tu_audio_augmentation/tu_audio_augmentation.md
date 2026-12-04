# Augment audio clips in Python

Compose audio preprocessing the same way as image preprocessing. Use one
pipeline to prepare deterministic evaluation audio and keyed training views.

## Run in Python

From the OASDK root:

```sh
python -m pip install oapython==0.21.0
python src/py/tutorials/audio/tu_audio_augmentation/tu_audio_augmentation.py
```

Pass an input audio file and an output directory to override the defaults.

## 1. Decode and inspect the source

The example uses the SDK narration clip. OA decodes it to FP32 audio, mixes
it to mono, and takes up to the first two seconds. The sample rate and clip
length are carried through the augmentation pipeline.

## 2. Compose the stages

```python
pipeline = oa.audio.Sequential([
	oa.audio.Normalize(-3.0),
	oa.audio.RandomGain(-6.0, -2.0),
	oa.audio.RandomNoise(8.0, 14.0),
	oa.audio.Clip(-1.0, 1.0),
])
evaluation = pipeline(input_audio)
training = pipeline(input_audio, key=(42, 0, 0))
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
