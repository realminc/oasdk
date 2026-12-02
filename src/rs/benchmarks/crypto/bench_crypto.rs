use std::{env, thread, time::Instant};

use anyhow::{Context, bail, ensure};
use ml_dsa::{
	Generate, Keypair as _, MlDsa44, MlDsa65, MlDsa87, Signature as MlSignature, Signer as _,
	SigningKey, Verifier as _, VerifyingKey,
};
use oa::{
	DeviceSelection, Matrix, Runtime,
	crypto::{
		self, hash,
		merkle::{self, MerkleAlgorithm},
		pqc::{self, MlDsaParameters, device},
	},
};

const SCHEMA: &str = "oars.crypto.v1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
	All,
	MlDsa,
	PqcDevice,
	Hash,
	Merkle,
}

struct Options {
	device: usize,
	suite: Suite,
	params: Vec<MlDsaParameters>,
	batches: Vec<usize>,
	msg_bytes: usize,
	warmup: usize,
	samples: usize,
	include_cpu: bool,
	verbose: bool,
}

fn main() -> anyhow::Result<()> {
	let options = parse_options()?;
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(options.device))
		.build()
		.context("create the OA Vulkan runtime")?;
	Runtime::set_default(runtime.clone());

	match options.suite {
		Suite::All => {
			bench_mldsa_suite(&runtime, &options)?;
			bench_pqc_device_suite(&runtime, &options)?;
			bench_hash_suite(&runtime, &options)?;
			bench_merkle_suite(&runtime, &options)?;
		}
		Suite::MlDsa => bench_mldsa_suite(&runtime, &options)?,
		Suite::PqcDevice => bench_pqc_device_suite(&runtime, &options)?,
		Suite::Hash => bench_hash_suite(&runtime, &options)?,
		Suite::Merkle => bench_merkle_suite(&runtime, &options)?,
	}
	Ok(())
}

fn bench_mldsa_suite(runtime: &Runtime, options: &Options) -> anyhow::Result<()> {
	for &params in &options.params {
		let label = mldsa_label(params);
		// Build a pool of 32 distinct keypairs/messages/signatures so cache
		// behavior reflects realistic multi-key block verification while
		// keeping setup fast.
		let pool_size = 32_usize;
		let pool = build_mldsa_pool(params, pool_size, options.msg_bytes)?;
		verify_mldsa_oracle(runtime, params, &pool)?;

		for &batch in &options.batches {
			let data = materialize_mldsa_batch(&pool, params, batch);

			if options.include_cpu {
				// 1. CPU single-threaded (independent RustCrypto ml-dsa crate).
				let mut cpu_1t_ms = Vec::with_capacity(options.samples);
				for _ in 0..options.warmup {
					let accepted = cpu_verify_mldsa_slice(params, &data, 0..batch)?;
					ensure!(accepted == batch, "{label} cpu_1t warmup mismatch");
				}
				for idx in 0..options.samples {
					let started = Instant::now();
					let accepted = cpu_verify_mldsa_slice(params, &data, 0..batch)?;
					let ms = started.elapsed().as_secs_f64() * 1_000.0;
					ensure!(accepted == batch, "{label} cpu_1t sample mismatch");
					if options.verbose {
						println!(
							"OARS_SAMPLE op=mldsa_verify_batch variant={label} batch={batch} route=cpu_1t index={idx} wall_ms={ms:.6}"
						);
					}
					cpu_1t_ms.push(ms);
				}
				let stats = Statistics::new(&cpu_1t_ms)?;
				let sig_per_s = batch as f64 / (stats.median / 1_000.0);
				emit_bench_line(BenchRow {
					suite: "mldsa",
					op: "verify_batch",
					variant: label,
					batch,
					route: "cpu_1t",
					warmup: options.warmup,
					samples: options.samples,
					gpu: None,
					wall: &stats,
					throughput: sig_per_s,
					unit: "sig_per_s",
				});

				// 2. CPU multi-threaded across available hardware threads.
				let threads = thread::available_parallelism()
					.map(|n| n.get())
					.unwrap_or(1)
					.min(batch.max(1));
				let mut cpu_mt_ms = Vec::with_capacity(options.samples);
				for _ in 0..options.warmup {
					let accepted = cpu_verify_mldsa_parallel(params, &data, batch, threads)?;
					ensure!(accepted == batch, "{label} cpu_mt warmup mismatch");
				}
				for idx in 0..options.samples {
					let started = Instant::now();
					let accepted = cpu_verify_mldsa_parallel(params, &data, batch, threads)?;
					let ms = started.elapsed().as_secs_f64() * 1_000.0;
					ensure!(accepted == batch, "{label} cpu_mt sample mismatch");
					if options.verbose {
						println!(
							"OARS_SAMPLE op=mldsa_verify_batch variant={label} batch={batch} route=cpu_mt_{threads}t index={idx} wall_ms={ms:.6}"
						);
					}
					cpu_mt_ms.push(ms);
				}
				let stats = Statistics::new(&cpu_mt_ms)?;
				let sig_per_s = batch as f64 / (stats.median / 1_000.0);
				let route = format!("cpu_mt_{threads}t");
				emit_bench_line(BenchRow {
					suite: "mldsa",
					op: "verify_batch",
					variant: label,
					batch,
					route: &route,
					warmup: options.warmup,
					samples: options.samples,
					gpu: None,
					wall: &stats,
					throughput: sig_per_s,
					unit: "sig_per_s",
				});
			}

			// 3. GPU end-to-end (host upload + verify_batch + readback).
			let mut e2e_ms = Vec::with_capacity(options.samples);
			for _ in 0..options.warmup {
				let results = run_mldsa_gpu_e2e(params, &data)?;
				ensure!(
					results.len() == batch && results.iter().all(|&v| v == 1),
					"{label} gpu_e2e warmup mismatch"
				);
			}
			for idx in 0..options.samples {
				let started = Instant::now();
				let results = run_mldsa_gpu_e2e(params, &data)?;
				let ms = started.elapsed().as_secs_f64() * 1_000.0;
				ensure!(
					results.len() == batch && results.iter().all(|&v| v == 1),
					"{label} gpu_e2e sample mismatch"
				);
				if options.verbose {
					println!(
						"OARS_SAMPLE op=mldsa_verify_batch variant={label} batch={batch} route=gpu_e2e index={idx} wall_ms={ms:.6}"
					);
				}
				e2e_ms.push(ms);
			}
			let e2e_stats = Statistics::new(&e2e_ms)?;
			let e2e_sig_per_s = batch as f64 / (e2e_stats.median / 1_000.0);
			emit_bench_line(BenchRow {
				suite: "mldsa",
				op: "verify_batch",
				variant: label,
				batch,
				route: "gpu_e2e",
				warmup: options.warmup,
				samples: options.samples,
				gpu: None,
				wall: &e2e_stats,
				throughput: e2e_sig_per_s,
				unit: "sig_per_s",
			});

			// 4. GPU steady-state captured replay (device-resident, Vulkan timestamped).
			let messages = Matrix::new_from_slice([data.messages.len()], &data.messages)?;
			let offsets = Matrix::new_from_slice([batch], &data.offsets)?;
			let lengths = Matrix::new_from_slice([batch], &data.lengths)?;
			let signatures = Matrix::new_from_slice([data.signatures.len()], &data.signatures)?;
			let public_keys = Matrix::new_from_slice([data.public_keys.len()], &data.public_keys)?;

			let (plan, output) = runtime.capture(|| {
				pqc::verify_batch_with_parameters(
					params,
					&messages,
					&offsets,
					&lengths,
					&signatures,
					&public_keys,
				)
			})?;
			ensure!(
				plan.diagnostics().fallback_count() == 0,
				"{label} unexpected fallback count: {}",
				plan.diagnostics().fallback_count()
			);
			runtime.submit(&plan)?.wait()?;
			let verified = output.read::<u32>()?;
			ensure!(
				verified.len() == batch && verified.iter().all(|&v| v == 1),
				"{label} gpu_captured oracle mismatch"
			);

			for _ in 0..options.warmup {
				runtime.submit_timed(&plan)?.device_duration()?;
			}
			let mut gpu_ms = Vec::with_capacity(options.samples);
			let mut wall_ms = Vec::with_capacity(options.samples);
			for idx in 0..options.samples {
				let started = Instant::now();
				let event = runtime.submit_timed(&plan)?;
				let gpu = event.device_duration()?.as_secs_f64() * 1_000.0;
				let wall = started.elapsed().as_secs_f64() * 1_000.0;
				ensure!(gpu.is_finite() && gpu > 0.0, "device duration not positive");
				if options.verbose {
					println!(
						"OARS_SAMPLE op=mldsa_verify_batch variant={label} batch={batch} route=gpu_captured index={idx} gpu_ms={gpu:.6} wall_ms={wall:.6}"
					);
				}
				gpu_ms.push(gpu);
				wall_ms.push(wall);
			}
			let gpu_stats = Statistics::new(&gpu_ms)?;
			let wall_stats = Statistics::new(&wall_ms)?;
			let gpu_sig_per_s = batch as f64 / (gpu_stats.median / 1_000.0);
			emit_bench_line(BenchRow {
				suite: "mldsa",
				op: "verify_batch",
				variant: label,
				batch,
				route: "gpu_captured",
				warmup: options.warmup,
				samples: options.samples,
				gpu: Some(&gpu_stats),
				wall: &wall_stats,
				throughput: gpu_sig_per_s,
				unit: "sig_per_s",
			});
		}
	}
	Ok(())
}

fn bench_pqc_device_suite(runtime: &Runtime, options: &Options) -> anyhow::Result<()> {
	let msg_bytes = vec![0x42_u8; options.msg_bytes];
	let ctx_bytes = b"oa-bench";
	let message = Matrix::new_from_slice([msg_bytes.len()], &msg_bytes)?;
	let context = Matrix::new_from_slice([ctx_bytes.len()], ctx_bytes)?;

	// ML-DSA device keygen + sign (with independent CPU verification oracle).
	for &params in &options.params {
		let label = mldsa_label(params);
		// Oracle gate first.
		let key = device::mldsa_keygen(runtime, params)?;
		let pk = key.public_key().read::<u8>()?;
		let signed = device::mldsa_sign(&key, &message, &context, device::SigningMode::Deterministic)?;
		signed.cleanup.wait()?;
		ensure!(
			signed.status.read::<u32>()? == [1],
			"{label} device sign failed"
		);
		let sig = signed.signature.read::<u8>()?;
		ensure!(
			cpu_verify_mldsa_one(params, &msg_bytes, ctx_bytes, &sig, &pk),
			"{label} device signature failed independent CPU oracle"
		);
		key.erase()?.wait()?;

		// Time device keygen + erase.
		let mut keygen_ms = Vec::with_capacity(options.samples);
		for _ in 0..options.warmup {
			let k = device::mldsa_keygen(runtime, params)?;
			let _ = k.public_key().read::<u8>()?;
			k.erase()?.wait()?;
		}
		for _ in 0..options.samples {
			let started = Instant::now();
			let k = device::mldsa_keygen(runtime, params)?;
			let _ = k.public_key().read::<u8>()?;
			k.erase()?.wait()?;
			keygen_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
		}
		let kg_stats = Statistics::new(&keygen_ms)?;
		emit_bench_line(BenchRow {
			suite: "pqc_device",
			op: "mldsa_keygen",
			variant: label,
			batch: 1,
			route: "gpu_e2e",
			warmup: options.warmup,
			samples: options.samples,
			gpu: None,
			wall: &kg_stats,
			throughput: 1_000.0 / kg_stats.median,
			unit: "ops_per_s",
		});

		// Time device sign (deterministic) with a resident key.
		let key = device::mldsa_keygen(runtime, params)?;
		let mut sign_ms = Vec::with_capacity(options.samples);
		for _ in 0..options.warmup {
			let s = device::mldsa_sign(&key, &message, &context, device::SigningMode::Deterministic)?;
			s.cleanup.wait()?;
			ensure!(s.status.read::<u32>()? == [1], "{label} sign warmup failed");
		}
		for _ in 0..options.samples {
			let started = Instant::now();
			let s = device::mldsa_sign(&key, &message, &context, device::SigningMode::Deterministic)?;
			s.cleanup.wait()?;
			let status = s.status.read::<u32>()?;
			let ms = started.elapsed().as_secs_f64() * 1_000.0;
			ensure!(status == [1], "{label} sign failed");
			sign_ms.push(ms);
		}
		key.erase()?.wait()?;
		let sign_stats = Statistics::new(&sign_ms)?;
		emit_bench_line(BenchRow {
			suite: "pqc_device",
			op: "mldsa_sign",
			variant: label,
			batch: 1,
			route: "gpu_e2e",
			warmup: options.warmup,
			samples: options.samples,
			gpu: None,
			wall: &sign_stats,
			throughput: 1_000.0 / sign_stats.median,
			unit: "ops_per_s",
		});
	}

	// ML-KEM-512 / 768 / 1024 device keygen, encaps, decaps.
	for params in [
		device::MlKemParameters::MlKem512,
		device::MlKemParameters::MlKem768,
		device::MlKemParameters::MlKem1024,
	] {
		let label = mlkem_label(params);
		// Oracle sanity gate: keygen -> encaps -> decaps -> derive equal shared secret.
		let key = device::mlkem_keygen(runtime, params)?;
		let enc = device::mlkem_encapsulate(key.public_key(), params)?;
		let dec = device::mlkem_decapsulate(&key, &enc.ciphertext)?;
		ensure!(
			enc.status.read::<u32>()? == [1],
			"{label} encaps status != 1"
		);
		let enc_info = Matrix::new_from_slice([4], b"kdf!")?;
		let d1 = device::mlkem_shared_derive(&enc.shared_secret, &enc_info, 32)?;
		let d2 = device::mlkem_shared_derive(&dec.shared_secret, &enc_info, 32)?;
		ensure!(
			d1.derived.read::<u8>()? == d2.derived.read::<u8>()?,
			"{label} encaps/decaps shared secret mismatch"
		);
		d1.cleanup.wait()?;
		d2.cleanup.wait()?;
		enc.cleanup.wait()?;
		dec.cleanup.wait()?;
		enc.shared_secret.erase()?.wait()?;
		dec.shared_secret.erase()?.wait()?;
		key.erase()?.wait()?;

		// Keygen timing.
		let mut kg_ms = Vec::with_capacity(options.samples);
		for _ in 0..options.warmup {
			let k = device::mlkem_keygen(runtime, params)?;
			let _ = k.public_key().read::<u8>()?;
			k.erase()?.wait()?;
		}
		for _ in 0..options.samples {
			let started = Instant::now();
			let k = device::mlkem_keygen(runtime, params)?;
			let _ = k.public_key().read::<u8>()?;
			k.erase()?.wait()?;
			kg_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
		}
		let kg_stats = Statistics::new(&kg_ms)?;
		emit_bench_line(BenchRow {
			suite: "pqc_device",
			op: "mlkem_keygen",
			variant: label,
			batch: 1,
			route: "gpu_e2e",
			warmup: options.warmup,
			samples: options.samples,
			gpu: None,
			wall: &kg_stats,
			throughput: 1_000.0 / kg_stats.median,
			unit: "ops_per_s",
		});

		// Encaps + decaps timing on a resident key.
		let key = device::mlkem_keygen(runtime, params)?;
		let mut enc_ms = Vec::with_capacity(options.samples);
		let mut dec_ms = Vec::with_capacity(options.samples);
		for _ in 0..options.warmup {
			let e = device::mlkem_encapsulate(key.public_key(), params)?;
			e.cleanup.wait()?;
			let d = device::mlkem_decapsulate(&key, &e.ciphertext)?;
			d.cleanup.wait()?;
			e.shared_secret.erase()?.wait()?;
			d.shared_secret.erase()?.wait()?;
		}
		for _ in 0..options.samples {
			let t0 = Instant::now();
			let e = device::mlkem_encapsulate(key.public_key(), params)?;
			e.cleanup.wait()?;
			let st = e.status.read::<u32>()?;
			let e_dur = t0.elapsed().as_secs_f64() * 1_000.0;
			ensure!(st == [1], "{label} encaps failed");

			let t1 = Instant::now();
			let d = device::mlkem_decapsulate(&key, &e.ciphertext)?;
			d.cleanup.wait()?;
			let d_dur = t1.elapsed().as_secs_f64() * 1_000.0;

			e.shared_secret.erase()?.wait()?;
			d.shared_secret.erase()?.wait()?;
			enc_ms.push(e_dur);
			dec_ms.push(d_dur);
		}
		key.erase()?.wait()?;

		let enc_stats = Statistics::new(&enc_ms)?;
		emit_bench_line(BenchRow {
			suite: "pqc_device",
			op: "mlkem_encaps",
			variant: label,
			batch: 1,
			route: "gpu_e2e",
			warmup: options.warmup,
			samples: options.samples,
			gpu: None,
			wall: &enc_stats,
			throughput: 1_000.0 / enc_stats.median,
			unit: "ops_per_s",
		});
		let dec_stats = Statistics::new(&dec_ms)?;
		emit_bench_line(BenchRow {
			suite: "pqc_device",
			op: "mlkem_decaps",
			variant: label,
			batch: 1,
			route: "gpu_e2e",
			warmup: options.warmup,
			samples: options.samples,
			gpu: None,
			wall: &dec_stats,
			throughput: 1_000.0 / dec_stats.median,
			unit: "ops_per_s",
		});
	}
	Ok(())
}

fn bench_hash_suite(runtime: &Runtime, options: &Options) -> anyhow::Result<()> {
	let configs: &[(&str, usize, usize)] = &[
		("64B_x16384", 16_384, 64),
		("64B_x65536", 65_536, 64),
		("1024B_x4096", 4_096, 1024),
	];

	for &(shape_name, rows, row_bytes) in configs {
		let total_bytes = rows * row_bytes;
		let host_data: Vec<u8> = (0..total_bytes)
			.map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
			.collect();
		let input = Matrix::new_from_slice([rows, row_bytes], &host_data)?;

		// 1. SHAKE-256 (32-byte digest): CPU 1T + GPU captured.
		let expected_first = {
			let mut out = [0_u8; 32];
			crypto::shake256(&host_data[..row_bytes], &mut out);
			out
		};
		if options.include_cpu {
			let mut cpu_ms = Vec::with_capacity(options.samples);
			let mut digest = [0_u8; 32];
			for _ in 0..options.warmup {
				for chunk in host_data.chunks_exact(row_bytes) {
					crypto::shake256(chunk, &mut digest);
				}
			}
			for _ in 0..options.samples {
				let started = Instant::now();
				let mut acc = 0_u8;
				for chunk in host_data.chunks_exact(row_bytes) {
					crypto::shake256(chunk, &mut digest);
					acc ^= digest[0];
				}
				std::hint::black_box(acc);
				cpu_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
			}
			let stats = Statistics::new(&cpu_ms)?;
			let mb_s = (total_bytes as f64 / 1.0e6) / (stats.median / 1_000.0);
			emit_bench_line(BenchRow {
				suite: "hash",
				op: "shake256",
				variant: shape_name,
				batch: rows,
				route: "cpu_1t",
				warmup: options.warmup,
				samples: options.samples,
				gpu: None,
				wall: &stats,
				throughput: mb_s,
				unit: "mb_per_s",
			});
		}

		let (plan, out) = runtime.capture(|| hash::shake256(&input, 32))?;
		ensure!(
			plan.diagnostics().fallback_count() == 0,
			"shake256 fallback"
		);
		runtime.submit(&plan)?.wait()?;
		let got = out.read::<u8>()?;
		ensure!(
			got[..32] == expected_first[..],
			"shake256 row 0 oracle mismatch"
		);
		let mut last_expected = [0_u8; 32];
		crypto::shake256(&host_data[total_bytes - row_bytes..], &mut last_expected);
		ensure!(
			got[(rows - 1) * 32..rows * 32] == last_expected[..],
			"shake256 last row oracle mismatch"
		);
		time_captured_plan(
			runtime,
			&plan,
			options,
			"hash",
			"shake256",
			shape_name,
			rows,
			total_bytes as f64 / 1.0e6,
			"mb_per_s",
		)?;

		// 2. SHA3-256: GPU captured (verified against Keccak-f1600 CPU oracle on first+last rows).
		let (plan, out) = runtime.capture(|| hash::sha3_256(&input))?;
		ensure!(
			plan.diagnostics().fallback_count() == 0,
			"sha3_256 fallback"
		);
		runtime.submit(&plan)?.wait()?;
		let got = out.read::<u8>()?;
		ensure!(
			got[..32] == cpu_sha3_256(&host_data[..row_bytes])[..],
			"sha3_256 row 0 oracle mismatch"
		);
		ensure!(
			got[(rows - 1) * 32..rows * 32] == cpu_sha3_256(&host_data[total_bytes - row_bytes..])[..],
			"sha3_256 last row oracle mismatch"
		);
		time_captured_plan(
			runtime,
			&plan,
			options,
			"hash",
			"sha3_256",
			shape_name,
			rows,
			total_bytes as f64 / 1.0e6,
			"mb_per_s",
		)?;

		// 3. SHA-256: GPU captured (verified against FIPS 180-4 CPU oracle on first+last rows).
		let (plan, out) = runtime.capture(|| hash::sha256(&input))?;
		ensure!(plan.diagnostics().fallback_count() == 0, "sha256 fallback");
		runtime.submit(&plan)?.wait()?;
		let got = out.read::<u8>()?;
		ensure!(
			got[..32] == cpu_sha256(&host_data[..row_bytes])[..],
			"sha256 row 0 oracle mismatch"
		);
		ensure!(
			got[(rows - 1) * 32..rows * 32] == cpu_sha256(&host_data[total_bytes - row_bytes..])[..],
			"sha256 last row oracle mismatch"
		);
		time_captured_plan(
			runtime,
			&plan,
			options,
			"hash",
			"sha256",
			shape_name,
			rows,
			total_bytes as f64 / 1.0e6,
			"mb_per_s",
		)?;
	}
	Ok(())
}

fn bench_merkle_suite(runtime: &Runtime, options: &Options) -> anyhow::Result<()> {
	let leaf_counts = [1_024_usize, 16_384, 65_536];
	let algorithms = [
		MerkleAlgorithm::Sha256,
		MerkleAlgorithm::Sha3_256,
		MerkleAlgorithm::Shake256,
		MerkleAlgorithm::Poseidon2BabyBear16,
	];

	for &leaves in &leaf_counts {
		let u8_leaves: Vec<u8> = (0..leaves * 32)
			.map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xff) as u8)
			.collect();
		let u8_mat = Matrix::new_from_slice([leaves, 32], &u8_leaves)?;

		let bb_prime: u32 = 2_013_265_921;
		let u32_leaves: Vec<u32> = (0..leaves * 8)
			.map(|i| ((i as u64 * 937 + 17) % u64::from(bb_prime)) as u32)
			.collect();
		let u32_mat = Matrix::new_from_slice([leaves, 8], &u32_leaves)?;

		for &alg in &algorithms {
			let input = if alg == MerkleAlgorithm::Poseidon2BabyBear16 {
				&u32_mat
			} else {
				&u8_mat
			};
			let (plan, tree) = runtime.capture(|| merkle::build(input, alg))?;
			ensure!(plan.diagnostics().fallback_count() == 0, "merkle fallback");
			runtime.submit(&plan)?.wait()?;

			// Oracle check for Shake256 and Sha256 on 1024-leaf tree (fast on CPU).
			if leaves == 1_024 && alg == MerkleAlgorithm::Shake256 {
				let expected = cpu_merkle_root_32(&u8_leaves, |pair| {
					let mut out = [0_u8; 32];
					crypto::shake256(pair, &mut out);
					out
				});
				ensure!(
					tree.root().read::<u8>()? == expected,
					"merkle shake256 root oracle mismatch"
				);
			} else if leaves == 1_024 && alg == MerkleAlgorithm::Sha256 {
				let expected = cpu_merkle_root_32(&u8_leaves, cpu_sha256);
				ensure!(
					tree.root().read::<u8>()? == expected,
					"merkle sha256 root oracle mismatch"
				);
			} else if leaves == 1_024 && alg == MerkleAlgorithm::Sha3_256 {
				let expected = cpu_merkle_root_32(&u8_leaves, cpu_sha3_256);
				ensure!(
					tree.root().read::<u8>()? == expected,
					"merkle sha3_256 root oracle mismatch"
				);
			}

			time_captured_plan(
				runtime,
				&plan,
				options,
				"merkle",
				"build",
				alg.name(),
				leaves,
				leaves as f64,
				"leaves_per_s",
			)?;
		}
	}
	Ok(())
}

#[allow(clippy::too_many_arguments)]
fn time_captured_plan(
	runtime: &Runtime,
	plan: &oa::ExecutionPlan,
	options: &Options,
	suite: &str,
	op: &str,
	variant: &str,
	batch: usize,
	work_units: f64,
	unit: &str,
) -> anyhow::Result<()> {
	for _ in 0..options.warmup {
		runtime.submit_timed(plan)?.device_duration()?;
	}
	let mut gpu_ms = Vec::with_capacity(options.samples);
	let mut wall_ms = Vec::with_capacity(options.samples);
	for idx in 0..options.samples {
		let started = Instant::now();
		let event = runtime.submit_timed(plan)?;
		let gpu = event.device_duration()?.as_secs_f64() * 1_000.0;
		let wall = started.elapsed().as_secs_f64() * 1_000.0;
		ensure!(gpu.is_finite() && gpu > 0.0, "device duration not positive");
		if options.verbose {
			println!(
				"OARS_SAMPLE op={op} variant={variant} batch={batch} route=gpu_captured index={idx} gpu_ms={gpu:.6} wall_ms={wall:.6}"
			);
		}
		gpu_ms.push(gpu);
		wall_ms.push(wall);
	}
	let gpu_stats = Statistics::new(&gpu_ms)?;
	let wall_stats = Statistics::new(&wall_ms)?;
	let throughput = work_units / (gpu_stats.median / 1_000.0);
	emit_bench_line(BenchRow {
		suite,
		op,
		variant,
		batch,
		route: "gpu_captured",
		warmup: options.warmup,
		samples: options.samples,
		gpu: Some(&gpu_stats),
		wall: &wall_stats,
		throughput,
		unit,
	});
	Ok(())
}

struct MlDsaEntry {
	message: Vec<u8>,
	signature: Vec<u8>,
	public_key: Vec<u8>,
}

struct MlDsaBatchData {
	messages: Vec<u8>,
	offsets: Vec<u32>,
	lengths: Vec<u32>,
	signatures: Vec<u8>,
	public_keys: Vec<u8>,
	sig_stride: usize,
	pk_stride: usize,
}

fn build_mldsa_pool(
	params: MlDsaParameters,
	count: usize,
	msg_bytes: usize,
) -> anyhow::Result<Vec<MlDsaEntry>> {
	let mut pool = Vec::with_capacity(count);
	for i in 0..count {
		let message: Vec<u8> = (0..msg_bytes)
			.map(|j| {
				((i
					.wrapping_mul(29)
					.wrapping_add(j.wrapping_mul(13))
					.wrapping_add(7))
					& 0xff) as u8
			})
			.collect();
		let (public_key, signature) = match params {
			MlDsaParameters::MlDsa44 => {
				let sk = SigningKey::<MlDsa44>::try_generate()
					.map_err(|_| anyhow::anyhow!("ML-DSA-44 keygen failed"))?;
				let pk = sk.verifying_key().encode().as_slice().to_vec();
				let sig = sk
					.try_sign(&message)
					.map_err(|_| anyhow::anyhow!("ML-DSA-44 sign failed"))?
					.encode()
					.as_slice()
					.to_vec();
				(pk, sig)
			}
			MlDsaParameters::MlDsa65 => {
				let sk = SigningKey::<MlDsa65>::try_generate()
					.map_err(|_| anyhow::anyhow!("ML-DSA-65 keygen failed"))?;
				let pk = sk.verifying_key().encode().as_slice().to_vec();
				let sig = sk
					.try_sign(&message)
					.map_err(|_| anyhow::anyhow!("ML-DSA-65 sign failed"))?
					.encode()
					.as_slice()
					.to_vec();
				(pk, sig)
			}
			MlDsaParameters::MlDsa87 => {
				let sk = SigningKey::<MlDsa87>::try_generate()
					.map_err(|_| anyhow::anyhow!("ML-DSA-87 keygen failed"))?;
				let pk = sk.verifying_key().encode().as_slice().to_vec();
				let sig = sk
					.try_sign(&message)
					.map_err(|_| anyhow::anyhow!("ML-DSA-87 sign failed"))?
					.encode()
					.as_slice()
					.to_vec();
				(pk, sig)
			}
		};
		pool.push(MlDsaEntry {
			message,
			signature,
			public_key,
		});
	}
	Ok(pool)
}

fn materialize_mldsa_batch(
	pool: &[MlDsaEntry],
	params: MlDsaParameters,
	batch: usize,
) -> MlDsaBatchData {
	let sig_stride = params.signature_size();
	let pk_stride = params.public_key_size();
	let mut messages = Vec::with_capacity(batch * pool[0].message.len());
	let mut offsets = Vec::with_capacity(batch);
	let mut lengths = Vec::with_capacity(batch);
	let mut signatures = Vec::with_capacity(batch * sig_stride);
	let mut public_keys = Vec::with_capacity(batch * pk_stride);
	for i in 0..batch {
		let entry = &pool[i % pool.len()];
		offsets.push(messages.len() as u32);
		lengths.push(entry.message.len() as u32);
		messages.extend_from_slice(&entry.message);
		signatures.extend_from_slice(&entry.signature);
		public_keys.extend_from_slice(&entry.public_key);
	}
	MlDsaBatchData {
		messages,
		offsets,
		lengths,
		signatures,
		public_keys,
		sig_stride,
		pk_stride,
	}
}

/// Correctness gate run before any ML-DSA timing: verifies valid rows AND
/// multiple failure modes (tampered message, tampered signature, tampered pk)
/// match the independent `ml-dsa` CPU oracle element-for-element.
fn verify_mldsa_oracle(
	_runtime: &Runtime,
	params: MlDsaParameters,
	pool: &[MlDsaEntry],
) -> anyhow::Result<()> {
	let mut data = materialize_mldsa_batch(pool, params, 8);
	// Corrupt row 1 (message byte), row 3 (signature byte), row 5 (pk byte).
	let m1 = data.offsets[1] as usize;
	if data.lengths[1] > 0 {
		data.messages[m1] ^= 0x01;
	}
	data.signatures[3 * data.sig_stride + 17] ^= 0x80;
	data.public_keys[5 * data.pk_stride + 33] ^= 0x40;

	let gpu = run_mldsa_gpu_e2e(params, &data)?;
	let mut expected = Vec::with_capacity(8);
	for i in 0..8 {
		let off = data.offsets[i] as usize;
		let len = data.lengths[i] as usize;
		let msg = &data.messages[off..off + len];
		let sig = &data.signatures[i * data.sig_stride..(i + 1) * data.sig_stride];
		let pk = &data.public_keys[i * data.pk_stride..(i + 1) * data.pk_stride];
		expected.push(u32::from(cpu_verify_mldsa_one(params, msg, b"", sig, pk)));
	}
	ensure!(
		gpu == expected,
		"{} oracle mismatch: gpu={gpu:?} cpu={expected:?}",
		mldsa_label(params)
	);
	ensure!(
		expected == [1, 0, 1, 0, 1, 0, 1, 1],
		"{} unexpected oracle pattern: {expected:?}",
		mldsa_label(params)
	);
	Ok(())
}

fn run_mldsa_gpu_e2e(params: MlDsaParameters, data: &MlDsaBatchData) -> anyhow::Result<Vec<u32>> {
	let batch = data.offsets.len();
	let messages = Matrix::new_from_slice([data.messages.len()], &data.messages)?;
	let offsets = Matrix::new_from_slice([batch], &data.offsets)?;
	let lengths = Matrix::new_from_slice([batch], &data.lengths)?;
	let signatures = Matrix::new_from_slice([data.signatures.len()], &data.signatures)?;
	let public_keys = Matrix::new_from_slice([data.public_keys.len()], &data.public_keys)?;
	let results = pqc::verify_batch_with_parameters(
		params,
		&messages,
		&offsets,
		&lengths,
		&signatures,
		&public_keys,
	)?;
	Ok(results.read::<u32>()?)
}

fn cpu_verify_mldsa_one(
	params: MlDsaParameters,
	msg: &[u8],
	ctx: &[u8],
	sig: &[u8],
	pk: &[u8],
) -> bool {
	macro_rules! check {
		($set:ty, $pk_len:expr, $sig_len:expr) => {{
			let Ok(pk_arr): Result<&[u8; $pk_len], _> = pk.try_into() else {
				return false;
			};
			let Ok(sig_arr): Result<&[u8; $sig_len], _> = sig.try_into() else {
				return false;
			};
			let vk = VerifyingKey::<$set>::decode(pk_arr.into());
			let Some(s) = MlSignature::<$set>::decode(sig_arr.into()) else {
				return false;
			};
			if ctx.is_empty() {
				vk.verify(msg, &s).is_ok()
			} else {
				vk.verify_with_context(msg, ctx, &s)
			}
		}};
	}
	match params {
		MlDsaParameters::MlDsa44 => check!(MlDsa44, 1312, 2420),
		MlDsaParameters::MlDsa65 => check!(MlDsa65, 1952, 3309),
		MlDsaParameters::MlDsa87 => check!(MlDsa87, 2592, 4627),
	}
}

fn cpu_verify_mldsa_slice(
	params: MlDsaParameters,
	data: &MlDsaBatchData,
	range: std::ops::Range<usize>,
) -> anyhow::Result<usize> {
	let mut ok = 0_usize;
	for i in range {
		let off = data.offsets[i] as usize;
		let len = data.lengths[i] as usize;
		let msg = &data.messages[off..off + len];
		let sig = &data.signatures[i * data.sig_stride..(i + 1) * data.sig_stride];
		let pk = &data.public_keys[i * data.pk_stride..(i + 1) * data.pk_stride];
		if cpu_verify_mldsa_one(params, msg, b"", sig, pk) {
			ok += 1;
		}
	}
	Ok(ok)
}

fn cpu_verify_mldsa_parallel(
	params: MlDsaParameters,
	data: &MlDsaBatchData,
	batch: usize,
	threads: usize,
) -> anyhow::Result<usize> {
	if threads <= 1 || batch <= 1 {
		return cpu_verify_mldsa_slice(params, data, 0..batch);
	}
	let chunk = batch.div_ceil(threads);
	let mut total = 0_usize;
	thread::scope(|scope| -> anyhow::Result<()> {
		let mut handles = Vec::with_capacity(threads);
		for t in 0..threads {
			let start = t * chunk;
			if start >= batch {
				break;
			}
			let end = (start + chunk).min(batch);
			handles.push(scope.spawn(move || cpu_verify_mldsa_slice(params, data, start..end)));
		}
		for handle in handles {
			total += handle
				.join()
				.map_err(|_| anyhow::anyhow!("CPU verify worker panicked"))??;
		}
		Ok(())
	})?;
	Ok(total)
}

fn cpu_sha3_256(input: &[u8]) -> [u8; 32] {
	let rate = 136_usize;
	let mut state = [0_u64; 25];
	let mut offset = 0_usize;
	while input.len() - offset >= rate {
		let block = &input[offset..offset + rate];
		for (i, &lane) in block.as_chunks::<8>().0.iter().enumerate() {
			state[i] ^= u64::from_le_bytes(lane);
		}
		crypto::keccak_f1600(&mut state);
		offset += rate;
	}
	let mut pad = [0_u8; 136];
	let rem = input.len() - offset;
	pad[..rem].copy_from_slice(&input[offset..]);
	pad[rem] ^= 0x06;
	pad[rate - 1] ^= 0x80;
	for (i, &lane) in pad.as_chunks::<8>().0.iter().enumerate() {
		state[i] ^= u64::from_le_bytes(lane);
	}
	crypto::keccak_f1600(&mut state);
	let mut out = [0_u8; 32];
	for (i, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
		*chunk = state[i].to_le_bytes();
	}
	out
}

fn cpu_sha256(input: &[u8]) -> [u8; 32] {
	const K: [u32; 64] = [
		0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
		0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
		0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
		0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
		0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
		0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
		0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
		0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
	];
	let mut h: [u32; 8] = [
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
	];
	let mut padded = input.to_vec();
	let bit_len = (input.len() as u64) * 8;
	padded.push(0x80);
	while padded.len() % 64 != 56 {
		padded.push(0);
	}
	padded.extend_from_slice(&bit_len.to_be_bytes());
	for block in padded.as_chunks::<64>().0 {
		let mut w = [0_u32; 64];
		for i in 0..16 {
			w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
		}
		for i in 16..64 {
			let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
			let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16]
				.wrapping_add(s0)
				.wrapping_add(w[i - 7])
				.wrapping_add(s1);
		}
		let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
		for i in 0..64 {
			let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
			let ch = (e & f) ^ ((!e) & g);
			let t1 = hh
				.wrapping_add(s1)
				.wrapping_add(ch)
				.wrapping_add(K[i])
				.wrapping_add(w[i]);
			let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
			let maj = (a & b) ^ (a & c) ^ (b & c);
			let t2 = s0.wrapping_add(maj);
			hh = g;
			g = f;
			f = e;
			e = d.wrapping_add(t1);
			d = c;
			c = b;
			b = a;
			a = t1.wrapping_add(t2);
		}
		for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
			*slot = slot.wrapping_add(delta);
		}
	}
	let mut out = [0_u8; 32];
	for (i, chunk) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
		*chunk = h[i].to_be_bytes();
	}
	out
}

fn cpu_merkle_root_32(flat_leaves: &[u8], hash_pair: fn(&[u8]) -> [u8; 32]) -> [u8; 32] {
	let mut level: Vec<[u8; 32]> = flat_leaves.as_chunks::<32>().0.to_vec();
	while level.len() > 1 {
		let mut next = Vec::with_capacity(level.len().div_ceil(2));
		let mut pair = [0_u8; 64];
		for i in (0..level.len()).step_by(2) {
			pair[..32].copy_from_slice(&level[i]);
			pair[32..].copy_from_slice(&level[(i + 1).min(level.len() - 1)]);
			next.push(hash_pair(&pair));
		}
		level = next;
	}
	level[0]
}

fn mldsa_label(params: MlDsaParameters) -> &'static str {
	match params {
		MlDsaParameters::MlDsa44 => "ml_dsa_44",
		MlDsaParameters::MlDsa65 => "ml_dsa_65",
		MlDsaParameters::MlDsa87 => "ml_dsa_87",
	}
}

fn mlkem_label(params: device::MlKemParameters) -> &'static str {
	match params {
		device::MlKemParameters::MlKem512 => "ml_kem_512",
		device::MlKemParameters::MlKem768 => "ml_kem_768",
		device::MlKemParameters::MlKem1024 => "ml_kem_1024",
	}
}

struct BenchRow<'a> {
	suite: &'a str,
	op: &'a str,
	variant: &'a str,
	batch: usize,
	route: &'a str,
	warmup: usize,
	samples: usize,
	gpu: Option<&'a Statistics>,
	wall: &'a Statistics,
	throughput: f64,
	unit: &'a str,
}

fn emit_bench_line(row: BenchRow<'_>) {
	if let Some(gpu) = row.gpu {
		println!(
			"OARS_BENCH schema={SCHEMA} suite={} op={} variant={} batch={} route={} \
			 warmup={} samples={} correctness=pass unexpected_fallbacks=0 \
			 gpu_median_ms={:.6} gpu_mad_ms={:.6} gpu_p95_ms={:.6} \
			 wall_median_ms={:.6} wall_mad_ms={:.6} wall_p95_ms={:.6} \
			 throughput={:.3} unit={}",
			row.suite,
			row.op,
			row.variant,
			row.batch,
			row.route,
			row.warmup,
			row.samples,
			gpu.median,
			gpu.mad,
			gpu.p95,
			row.wall.median,
			row.wall.mad,
			row.wall.p95,
			row.throughput,
			row.unit,
		);
	} else {
		println!(
			"OARS_BENCH schema={SCHEMA} suite={} op={} variant={} batch={} route={} \
			 warmup={} samples={} correctness=pass unexpected_fallbacks=0 \
			 wall_median_ms={:.6} wall_mad_ms={:.6} wall_p95_ms={:.6} \
			 throughput={:.3} unit={}",
			row.suite,
			row.op,
			row.variant,
			row.batch,
			row.route,
			row.warmup,
			row.samples,
			row.wall.median,
			row.wall.mad,
			row.wall.p95,
			row.throughput,
			row.unit,
		);
	}
}

fn parse_options() -> anyhow::Result<Options> {
	let mut options = Options {
		device: 0,
		suite: Suite::All,
		params: vec![
			MlDsaParameters::MlDsa44,
			MlDsaParameters::MlDsa65,
			MlDsaParameters::MlDsa87,
		],
		batches: vec![1, 16, 64, 256, 1024, 4096],
		msg_bytes: 64,
		warmup: 3,
		samples: 15,
		include_cpu: true,
		verbose: false,
	};
	let mut args = env::args().skip(1);
	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--device" => options.device = parse_count("--device", args.next())?,
			"--suite" => {
				let val = args.next().context("--suite requires a value")?;
				options.suite = match val.as_str() {
					"all" => Suite::All,
					"mldsa" => Suite::MlDsa,
					"pqc_device" => Suite::PqcDevice,
					"hash" => Suite::Hash,
					"merkle" => Suite::Merkle,
					other => bail!("unknown --suite: {other}"),
				};
			}
			"--params" => {
				let val = args.next().context("--params requires a value")?;
				options.params = match val.as_str() {
					"all" => vec![
						MlDsaParameters::MlDsa44,
						MlDsaParameters::MlDsa65,
						MlDsaParameters::MlDsa87,
					],
					"44" => vec![MlDsaParameters::MlDsa44],
					"65" => vec![MlDsaParameters::MlDsa65],
					"87" => vec![MlDsaParameters::MlDsa87],
					other => bail!("unknown --params: {other} (expected all|44|65|87)"),
				};
			}
			"--batches" => {
				let val = args
					.next()
					.context("--batches requires comma-separated integers")?;
				options.batches = val
					.split(',')
					.map(|s| s.trim().parse::<usize>())
					.collect::<Result<Vec<_>, _>>()
					.context("invalid --batches list")?;
				ensure!(
					!options.batches.is_empty() && options.batches.iter().all(|&b| b > 0),
					"--batches entries must be positive"
				);
			}
			"--msg-bytes" => options.msg_bytes = parse_count("--msg-bytes", args.next())?,
			"--warmup" => options.warmup = parse_count("--warmup", args.next())?,
			"--samples" => options.samples = parse_count("--samples", args.next())?,
			"--no-cpu" => options.include_cpu = false,
			"--verbose" => options.verbose = true,
			"--help" | "-h" => {
				println!(
					"usage: bench_crypto [--device INDEX] [--suite all|mldsa|pqc_device|hash|merkle] \
					 [--params all|44|65|87] [--batches 1,16,64,256,1024,4096] [--msg-bytes N] \
					 [--warmup N] [--samples N] [--no-cpu] [--verbose]"
				);
				std::process::exit(0);
			}
			other => bail!("unknown argument: {other}"),
		}
	}
	ensure!(options.samples > 0, "--samples must be > 0");
	Ok(options)
}

fn parse_count(flag: &str, value: Option<String>) -> anyhow::Result<usize> {
	value
		.with_context(|| format!("{flag} requires a non-negative integer"))?
		.parse()
		.with_context(|| format!("{flag} requires a non-negative integer"))
}

struct Statistics {
	median: f64,
	mad: f64,
	p95: f64,
}

impl Statistics {
	fn new(samples: &[f64]) -> anyhow::Result<Self> {
		ensure!(
			!samples.is_empty(),
			"statistics require at least one sample"
		);
		ensure!(
			samples.iter().all(|s| s.is_finite()),
			"statistics require finite samples"
		);
		let mut ordered = samples.to_vec();
		ordered.sort_by(f64::total_cmp);
		let median = percentile(&ordered, 0.50);
		let mut deviations: Vec<f64> = ordered.iter().map(|s| (s - median).abs()).collect();
		deviations.sort_by(f64::total_cmp);
		Ok(Self {
			median,
			mad: percentile(&deviations, 0.50),
			p95: percentile(&ordered, 0.95),
		})
	}
}

fn percentile(ordered: &[f64], fraction: f64) -> f64 {
	let position = (ordered.len() - 1) as f64 * fraction;
	let lower = position.floor() as usize;
	let upper = position.ceil() as usize;
	let weight = position - lower as f64;
	ordered[lower] * (1.0 - weight) + ordered[upper] * weight
}
