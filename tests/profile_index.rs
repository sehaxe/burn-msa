#![allow(missing_docs, non_snake_case)]
use std::time::Instant;
use burn::tensor::{Distribution, Tensor};
use burn_cuda::Cuda;
use burn_msa::{MsaConfig, MsaModule, TopKSelector};

type B = Cuda;

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn profile_index() {
    let dev = Default::default();
    let dm = 512; let nq = 8; let nk = 2; let dh = 64; let di = 64; let bs = 64; let tk = 8;
    let batch = 1; let Sq = 256; let Sk = 4096;
    let scale_idx = (di as f64).sqrt();

    let cfg = MsaConfig {
        d_model: dm, n_heads_q: nq, n_heads_kv: nk, d_head: dh, d_idx: di,
        block_size: bs, topk: tk, causal: false, force_local_block: false,
        use_kl_loss: false, warmup_steps: 0, kl_coeff: 0.0, gradient_detach: true,
    };

    let m = MsaModule::<B>::new(&cfg, &dev);
    let q = Tensor::<B, 3>::random([batch, Sq, dm], Distribution::Normal(0.0, 1.0), &dev);
    let kv = Tensor::<B, 3>::random([batch, Sk, dm], Distribution::Normal(0.0, 1.0), &dev);

    println!("\n{:=^65}", "");
    println!("  Index branch profiling — d=512, Sq=256, Sk=4096, bs=64");
    println!("  PyTorch baseline: index+topk ≈ 150us, attention ≈ 1900us");
    println!("{:=^65}", "");

    let warmup = 5; let runs = 50;

    // q_proj
    for _ in 0..warmup { let _ = m.index_branch.q_proj.forward(q.clone()); }
    let start = Instant::now();
    for _ in 0..runs { let _ = m.index_branch.q_proj.forward(q.clone()); }
    println!("  q_proj ({}→{})              {:>8.0} us", dm, nk*di, start.elapsed().as_secs_f64()/runs as f64*1e6);

    // k_proj
    for _ in 0..warmup { let _ = m.index_branch.k_proj.forward(kv.clone()); }
    let start = Instant::now();
    for _ in 0..runs { let _ = m.index_branch.k_proj.forward(kv.clone()); }
    println!("  k_proj ({}→{})              {:>8.0} us", dm, di, start.elapsed().as_secs_f64()/runs as f64*1e6);

    // forward()
    for _ in 0..warmup { let _ = m.index_branch.forward(q.clone(), kv.clone(), nk, di); }
    let start = Instant::now();
    for _ in 0..runs { let _ = m.index_branch.forward(q.clone(), kv.clone(), nk, di); }
    println!("  forward() (both proj)      {:>8.0} us", start.elapsed().as_secs_f64()/runs as f64*1e6);

    // compute_block_scores
    let (qi, ki) = m.index_branch.forward(q.clone(), kv.clone(), nk, di);
    for _ in 0..warmup { let _ = m.index_branch.compute_block_scores(qi.clone(), ki.clone(), bs, scale_idx, false); }
    let start = Instant::now();
    for _ in 0..runs { let _ = m.index_branch.compute_block_scores(qi.clone(), ki.clone(), bs, scale_idx, false); }
    let t_scores = start.elapsed().as_secs_f64()/runs as f64*1e6;
    println!("  compute_block_scores        {:>8.0} us", t_scores as u64);

    // full index branch (forward + scores)
    for _ in 0..warmup {
        let (qi, ki) = m.index_branch.forward(q.clone(), kv.clone(), nk, di);
        let _ = m.index_branch.compute_block_scores(qi, ki, bs, scale_idx, false);
    }
    let start = Instant::now();
    for _ in 0..runs {
        let (qi, ki) = m.index_branch.forward(q.clone(), kv.clone(), nk, di);
        let _ = m.index_branch.compute_block_scores(qi, ki, bs, scale_idx, false);
    }
    let t_full_idx = start.elapsed().as_secs_f64()/runs as f64*1e6;
    println!("  full index branch           {:>8.0} us", t_full_idx as u64);

    // permute→reshape→permute
    let bscores = m.index_branch.compute_block_scores(qi.clone(), ki.clone(), bs, scale_idx, false);
    let [b2, hk, sq2, nb] = bscores.dims();
    for _ in 0..warmup {
        let _ = bscores.clone().permute([0,1,3,2]).reshape::<3,_>([b2*hk,nb,sq2]).permute([0,2,1]);
    }
    let start = Instant::now();
    for _ in 0..runs {
        let _ = bscores.clone().permute([0,1,3,2]).reshape::<3,_>([b2*hk,nb,sq2]).permute([0,2,1]);
    }
    let t_p = start.elapsed().as_secs_f64()/runs as f64*1e6;
    println!("  permute→reshape→permute     {:>8.0} us", t_p as u64);

    // topk_with_indices
    let s3d = bscores.clone().permute([0,1,3,2]).reshape::<3,_>([b2*hk,nb,sq2]).permute([0,2,1]);
    let sel = TopKSelector::new(tk, bs, false);
    for _ in 0..warmup { let _ = sel.select(s3d.clone()); }
    let start = Instant::now();
    for _ in 0..runs { let _ = sel.select(s3d.clone()); }
    let t_topk = start.elapsed().as_secs_f64()/runs as f64*1e6;
    println!("  topk_with_indices           {:>8.0} us", t_topk as u64);

    // full index+topk (e2e)
    for _ in 0..warmup {
        let (qii, kii) = m.index_branch.forward(q.clone(), kv.clone(), nk, di);
        let bscores = m.index_branch.compute_block_scores(qii, kii, bs, scale_idx, false);
        let [b2, hk, sq2, nb] = bscores.dims();
        let s3d = bscores.permute([0,1,3,2]).reshape::<3,_>([b2*hk,nb,sq2]).permute([0,2,1]);
        let _ = TopKSelector::new(tk, bs, false).select(s3d);
    }
    let start = Instant::now();
    for _ in 0..runs {
        let (qii, kii) = m.index_branch.forward(q.clone(), kv.clone(), nk, di);
        let bscores = m.index_branch.compute_block_scores(qii, kii, bs, scale_idx, false);
        let [b2, hk, sq2, nb] = bscores.dims();
        let s3d = bscores.permute([0,1,3,2]).reshape::<3,_>([b2*hk,nb,sq2]).permute([0,2,1]);
        let _ = TopKSelector::new(tk, bs, false).select(s3d);
    }
    let t_idx_topk = start.elapsed().as_secs_f64()/runs as f64*1e6;
    println!("  full index+topk (e2e)       {:>8.0} us", t_idx_topk as u64);

    // attention-only
    let bs2 = m.index_branch.compute_block_scores(qi.clone(), ki.clone(), bs, scale_idx, false);
    let [b3, hk3, sq3, nb3] = bs2.dims();
    let s3d2 = bs2.permute([0,1,3,2]).reshape::<3,_>([b3*hk3,nb3,sq3]).permute([0,2,1]);
    let atk = TopKSelector::new(tk, bs, false).select(s3d2).dims()[2];
    let bs3 = m.index_branch.compute_block_scores(qi.clone(), ki.clone(), bs, scale_idx, false);
    let [b4, hk4, sq4, nb4] = bs3.dims();
    let s3d3 = bs3.permute([0,1,3,2]).reshape::<3,_>([b4*hk4,nb4,sq4]).permute([0,2,1]);
    let bi = TopKSelector::new(tk, bs, false).select(s3d3).reshape::<4,_>([batch, hk4, Sq, atk]);
    let (qp, kp, vp) = {
        let a = &m.attention;
        (a.q_proj.forward(q.clone()), a.k_proj.forward(kv.clone()), a.v_proj.forward(kv.clone()))
    };
    let a_runs = 10;
    for _ in 0..warmup { let _ = m.attention.forward_sparse(qp.clone(), kp.clone(), vp.clone(), bi.clone()); }
    let start = Instant::now();
    for _ in 0..a_runs { let _ = m.attention.forward_sparse(qp.clone(), kp.clone(), vp.clone(), bi.clone()); }
    let t_attn = start.elapsed().as_secs_f64()/a_runs as f64*1e6;
    println!("  attention-only (sparse)     {:>8.0} us", t_attn as u64);

    // Full forward_cross
    let m2 = MsaModule::<B>::new(&cfg, &dev);
    let qf = Tensor::<B, 3>::random([batch, Sq, dm], Distribution::Normal(0.0, 1.0), &dev);
    let kvf = Tensor::<B, 3>::random([batch, Sk, dm], Distribution::Normal(0.0, 1.0), &dev);
    for _ in 0..warmup { let _ = m2.forward_cross(qf.clone(), kvf.clone()); }
    let start = Instant::now();
    for _ in 0..a_runs { let _ = m2.forward_cross(qf.clone(), kvf.clone()); }
    let t_full = start.elapsed().as_secs_f64()/a_runs as f64*1e6;
    println!("  full forward_cross          {:>8.0} us", t_full as u64);

    println!("\n  --- Summary (vs PyTorch ~4300us full) ---");
    println!("  index+topk:  {:>6.0} us ({:.0}%)", t_idx_topk, t_idx_topk/t_full*100.0);
    println!("  attention:   {:>6.0} us ({:.0}%)", t_attn, t_attn/t_full*100.0);
    println!("  overhead:    {:>6.0} us ({:.0}%)", t_full-t_idx_topk-t_attn, (t_full-t_idx_topk-t_attn)/t_full*100.0);
    println!("  total:       {:>6.0} us", t_full);
    println!();
}
