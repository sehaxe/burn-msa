use burn_msa::{MsaCache, MsaConfig, MsaModule};
use burn_ndarray::NdArray;

type B = NdArray;

fn main() {
    let device = Default::default();
    let cfg = MsaConfig::new(128, 4, 2, 32, 16);
    println!(
        "d_model={} n_heads_q={} n_heads_kv={} topk={} block_size={}",
        cfg.d_model, cfg.n_heads_q, cfg.n_heads_kv, cfg.topk, cfg.block_size
    );
    cfg.validate().expect("invalid config");

    let module = MsaModule::<B>::new(&cfg, &device);

    let x = burn::tensor::Tensor::<B, 3>::random(
        [2, 16, 128],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let result = module.forward(x);
    println!("self-attn output: {:?}", result.output.dims());
    assert_eq!(result.output.dims(), [2, 16, 128]);

    let q = burn::tensor::Tensor::<B, 3>::random(
        [2, 8, 128],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let kv = burn::tensor::Tensor::<B, 3>::random(
        [2, 32, 128],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &device,
    );
    let result = module.forward_cross(q, kv);
    println!("cross-attn output: {:?}", result.output.dims());
    assert_eq!(result.output.dims(), [2, 8, 128]);

    let k = burn::tensor::Tensor::<B, 4>::ones([1, 2, 3, 32], &device);
    let v = burn::tensor::Tensor::<B, 4>::ones([1, 2, 3, 32], &device);
    let ki = burn::tensor::Tensor::<B, 4>::ones([1, 1, 3, 16], &device);
    let cache = MsaCache::new(k, v, ki);
    let new_k = burn::tensor::Tensor::<B, 4>::ones([1, 2, 1, 32], &device);
    let new_v = burn::tensor::Tensor::<B, 4>::ones([1, 2, 1, 32], &device);
    let new_ki = burn::tensor::Tensor::<B, 4>::ones([1, 1, 1, 16], &device);
    let cache = cache.update(new_k, new_v, new_ki);
    println!("cache after update: {:?}", cache.k_cache.dims());
    assert_eq!(cache.k_cache.dims(), [1, 2, 4, 32]);

    println!("All checks passed");
}
