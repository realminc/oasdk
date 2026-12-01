<p align="center">
  <a href="https://realminc.github.io/developer/oa/reference/sdk">
    <img src="asset/image/coverMl.jpg" width="100%" alt="OA SDK machine learning cover">
  </a>
</p>

# OA SDK

**Runnable tutorials, examples, and benchmarks for the OA runtime.**

The SDK is a standalone `oasdk` Cargo crate that builds on OA's public API.

## Structure

```
oasdk/
├── Cargo.toml          # the `oasdk` crate manifest
├── build.rs            # SDK shader compilation (slang -> SPIR-V)
├── src/
│   ├── rs/
│   │   ├── lib/            # SDK library modules (ml, data, workloads)
│   │   │   └── ml/rl/      # CartPole and LunarLander environments
│   │   ├── tutorials/      # runnable tu_* Rust workflows
│   │   ├── examples/       # runnable ex_* Rust demos
│   │   ├── benchmarks/     # correctness-gated measurement workloads
│   │   └── apps/           # larger applications (ALM training/generation)
│   ├── slang/              # SDK-owned compute shaders
│   │   └── ml/rl/          # environment kernels (extension dispatch)
│   └── py/                 # Python examples and tutorials (.py)
├── asset/              # shared SDK assets
└── test/rs/            # sdk harness, support fixtures and workload tests
```

## Extension kernels

SDK-owned shaders under `src/slang/` compile to SPIR-V at SDK build time and run
through the public `oa::compute` extension-kernel API: `Kernel::compile`
validates the SPIR-V ABI, `Runtime::dispatch_kernel` records the dispatch with
explicit `KernelBinding::{Read,Write,ReadWrite}` accesses through OA's ordinary
session graph, barriers, batching, and completion. The built-in `KernelId`
registry stays closed; SDK kernels are never schema operations.

The vectorized CartPole (`oasdk::ml::rl::CartPole`) and LunarLander
(`oasdk::ml::rl::LunarLander3dVector`) environments are the reference consumers:
each compiles its reset/step kernels once per environment object and dispatches
them through the same `Runtime`, transaction, and Event lifecycle as every other
OA operation. Hardware tests compare reset, seeded multi-lane traces, and
complete contact/terminal episodes against independent scalar host oracles.

## Rust tutorials and examples

```sh
cargo run --release --example tu_core_basics
cargo run --release --example tu_nlp_char_transformer
cargo run --release --example tu_rl_cart_pole_ppo
```

Tutorial targets are prefixed `tu_*`, examples `ex_*`, benchmarks `bench_*`/`*_bench`,
and profilers `*_profile`. The complete canonical 5x3 NLP comparison matrix
(RNN, GRU, Transformer, sparse MoE, Mamba-3 over Char, packed-U8 Byte, and BPE
tokenizers) plus the `tu_nlp_byte_empyrealm` fidelity variant is under
`src/rs/tutorials/ml/nlp/`.

The [Fashion-MNIST walkthrough](src/py/tutorials/ml/tu_ml_fashion_mnist/tu_ml_fashion_mnist.md)
trains and verifies the same clothing classifier in Rust and Python using OADS
and OA, with headless dataset previews and prediction plots.

## Python preview

`oapython` is the native Python distribution for the Rust OA runtime. It
installs the `oa` import package and mirrors Rust's public module structure:

```python
import oa

runtime = oa.Runtime()
one = oa.matrix.ones([2, 3], runtime)
total = oa.matrix.add(one, oa.matrix.full([2, 3], 2.0, runtime))
assert total.read_f32() == [3.0] * 6
```

Install `oapython` from PyPI or use a native extension built from the OA
checkout. Python examples and tutorials live under
`src/py/{examples,tutorials}`:

```sh
python src/py/tutorials/ml/tu_ml_basics/tu_ml_basics.py
```

<p align="center">
  <a href="https://realminc.github.io/landing/">
    <img src="asset/docs/readme/realmIdentityAscii.gif" width="100%" alt="Realm animated ASCII identity">
  </a>
</p>
