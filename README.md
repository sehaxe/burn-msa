# burn-msa - MiniMax Sparse Attention

[![Crates.io](https://img.shields.io/crates/v/burn-msa)](https://crates.io/crates/burn-msa)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Burn](https://img.shields.io/badge/Burn-0.21-orange.svg)](https://burn.dev)
[![MS-DSA](https://img.shields.io/badge/stack-Burn%20%2B%20cubecl-purple.svg)](#architecture)

**Block-sparse attention** for the [Burn](https://burn.dev) deep learning
framework. Reduces attention from `O(S_q × S_kv)` to `O(S_q × topk × block_size)`
by selecting the top-K KV blocks per query position via a lightweight index branch.

> Algorithm reference: [MiniMax Sparse Attention](https://github.com/MiniMax-AI/MSA).

Per-GQA-group top-k block selection with GPU-sync-free indexer. 5D batched
matmul kernel launches **one kernel per KV head** instead of per-token per-head.
Works on any Burn backend: CUDA, WGPU, NdArray.

## Requirements

- **Rust**: ≥ 1.75
- **Burn**: 0.21
- **GPU** (optional): CUDA or Vulkan/Metal via WGPU

## Install

```bash
cargo add burn-msa
```

Or in `Cargo.toml`:

```toml
[dependencies]
burn-msa = "0.1"
```

Enable CUDA:

```toml
burn-msa = { version = "0.1", features = ["cuda"] }
```

## Quick start

```rust
use burn_ndarray::NdArray;
use burn_msa::{MsaConfig, MsaModule};

let device = Default::default();
let cfg = MsaConfig::new(768, 12, 4, 64, 64);
let module = MsaModule::<NdArray>::new(&cfg, &device);

// Self-attention: Q, K, V from the same input
let x = Tensor::random([1, 128, 768], Distribution::Normal(0.0, 1.0), &device);
let result = module.forward(x);
let output = result.output;  // [batch, seq, d_model]

// Cross-attention: separate Q and KV inputs
let q = Tensor::random([1, 64, 768], Distribution::Normal(0.0, 1.0), &device);
let kv = Tensor::random([1, 256, 768], Distribution::Normal(0.0, 1.0), &device);
let result = module.forward_cross(q, kv);

// Dense GQA fallback (no sparsity)
let output = module.forward_dense(hidden_states, kv_states);
```

## Architecture

```
Input [B, T, D] ──→ IndexBranch ──→ TopKSelector ──→ SparseAttention ──→ Output
                      │                   │                  │
                      │ Q·K^T / √d_idx   │ topk blocks      │ gather K/V
                      │ per-block max    │ per GQA group    │ 5D matmul
                      │                  │                  │ softmax
                      │                  │                  │ output proj
```

1. **Index branch** projects Q/K into low-dim space (`d_idx`), scores each
   KV block via max-pooling.
2. **TopK selector** picks `topk` highest-scoring blocks per GQA group -
   GPU-sync-free.
3. **Sparse attention** gathers K/V from selected blocks via single batched
   gather, then 5D batched matmul for scores and output.

## Configuration

| Field | Default | Description |
|-------|---------|-------------|
| `d_model` | 1152 | Hidden size |
| `n_heads_q` | 18 | Query heads |
| `n_heads_kv` | 1 | KV heads (GQA factor) |
| `d_head` | 64 | Head dimension |
| `d_idx` | 32 | Index projection dimension |
| `block_size` | 128 | Tokens per KV block |
| `topk` | 16 | Blocks selected per query |
| `causal` | true | Causal masking |
| `use_kl_loss` | true | KL alignment loss for index branch |
| `kl_coeff` | 0.1 | KL loss weight |

## Performance

Benchmarked on RTX 5060 Ti, Burn 0.21 vs the original PyTorch MSA
(https://github.com/MiniMax-AI/MSA, gather-based sparse attention).

**vs the burn tensor path** the fused kernel is **~2050× faster** (1.6 ms vs
3.31 s at b=4, hq=32, kv=8, S=2048, attended=512) and the index branch's
peak memory is cut **8×** (536 MB → 67 MB, chunked block scores).

**vs the original PyTorch MSA** (cuBLAS gather+matmul+softmax):

| Config | burn fused | PyTorch | burn vs PT |
|--------|-----------|---------|------------|
| small (att=128) | 0.21 ms | 0.25 ms | **1.2×** |
| med (att=256) | 0.60 ms | 0.26 ms | 0.4× |
| large (att=512) | 2.49 ms | 0.81 ms | 0.3× |
| xl (att=2048) | 47 ms | 13.5 ms | 0.3× |
| prefill 8k | 3.99 ms | 2.06 ms | 0.5× |
| decode 64k (S=1) | 1.46 ms | 0.19 ms | 0.13× |

The fused kernel wins at small attended sizes (no gather materialization, no
O(S²)) but its per-query serial loops lose to PyTorch's batched cuBLAS
matmuls at medium+ attended and at decode (under-parallelized for S=1). A
flash-style tiled kernel (shared-memory k/v staging, online softmax) is the
path to beating PyTorch across the board.

**Memory vs the original PyTorch MSA** (xl config, gather-based):
PyTorch materializes the 5D gather indices + k_sel + v_sel
([B,Hkv,Sq,att,d] each) — **~4.3 GB peak**. The fused kernel computes the
attended k/v in registers/shared — **~20 MB peak** (~215× less).

**vs the burn tensor path** the fused kernel is **~2050× faster** and
**~8× less peak memory** for the block scores.

## Training with KL alignment

```rust
let mut cfg = MsaConfig::new(768, 12, 4, 64, 64);
cfg.use_kl_loss = true;
cfg.kl_coeff = 0.1;

let module = MsaModule::<NdArray>::new(&cfg, &device);
let result = module.forward(x);
if let Some(kl_loss) = result.kl_loss {
    let total_loss = ce_loss + kl_loss;
}
```

## KV-cache decoding

```rust
use burn_msa::MsaCache;

let cache = MsaCache::new(k, v, k_idx);
let cache = cache.update(new_k, new_v, new_k_idx);
```

## Layout

```
src/
  lib.rs              Crate root, re-exports
  attention.rs        SparseAttention, 5D batched GQA kernel
  index_branch.rs     Low-dim Q/K projections, block scoring
  topk.rs             GPU-sync-free top-K block selector
  module.rs           MsaModule: unified forward API
  config.rs           MsaConfig with validation
  loss.rs             KL alignment loss
  cache.rs            KV-cache for incremental decoding
  kernel/             Experimental cubecl kernels
tests/
  basic.rs            22 unit + integration tests
  bench.rs            10-section performance benchmarks
  bench_vs_pt.rs      Head-to-head PyTorch comparison
examples/
  simple_msa.rs       Minimal usage example
```

## License

AGPL-3.0. See [LICENSE](LICENSE).
