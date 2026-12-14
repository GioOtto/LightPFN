"""Tests for optional CUDA Triton kernels, streaming FlashAttention-LSE, O(n) r_train, and regressor big-table VRAM."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import lightpfn.model._triton_ops as T
import lightpfn.model.layers as L
import lightpfn.model.lightpfn as M
import lightpfn.regressor as REG
import lightpfn.sklearn as SK
from lightpfn.model.lightpfn import Config, LightPFN, PermutedTable
from lightpfn.regressor import LightPFNRegressor, V15Regressor
from lightpfn.sklearn import LightPFNClassifier

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
triton_gpu = pytest.mark.skipif(not T.HAS_TRITON, reason="CUDA Triton required")


def _cfg(col_dim=64, head="classification", **overrides):
    base = dict(
        col_dim=col_dim, col_blocks=2, col_heads=4, n_inducing=16,
        row_blocks=2, row_heads=4, n_cls=4,
        icl_blocks=5, icl_heads=4, icl_kv_heads_test=1, n_thinking=8,
        ff_factor=2, n_freq=16, n_ecdf_freq=4, group_offsets=(0, 1, 3),
        decoder_heads=4, label_slots=16,
        row_mode="summary", row_refine=True, row_refine_rounds=2,
        cat_adapter=True, head=head,
        icl_mode="hybrid_ha", icl_n_latents=16, icl_anchor_rotate=True,
        icl_hedgehog_dim=32, icl_hybrid_layers=(2,),
    )
    base.update(overrides)
    return Config(**base)


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("r_cpu", [False, True])
def test_stats_streaming_matches_exact_cpu(offload, r_cpu):
    """stats_streaming matches stats() and exact mid-ranks including NaNs, ties, and constant columns."""
    rng = np.random.default_rng(11)
    X = rng.standard_normal((257, 11), dtype=np.float32)
    X[::7, 1] = np.nan
    X[::3, 2] = 0.25  # ties
    X[:, 3] = 4.0     # constant
    X[:, 4] = np.nan  # all NaN
    Xt = torch.from_numpy(X)
    ref = M.CellEmbedder.stats(Xt[None])
    got = M.CellEmbedder.stats_streaming(Xt, "cpu", offload_sorted=offload, compute_r_train=True, r_train_cpu=r_cpu)
    for k in ("mean", "std", "sorted", "cnt"):
        torch.testing.assert_close(got[k], ref[k], rtol=0, atol=1e-6, equal_nan=True)
    _, r_ref, _ = M.CellEmbedder._normalize_plain(Xt[None], ref)
    r_got = got["r_train"].float() / 65535.0
    assert (r_got - r_ref[0]).abs().max().item() <= 1e-5


@cuda
def test_stats_streaming_host_backed_gpu():
    """Host-backed X + offloaded CPU sorted + GPU r_train match GPU stats and CPU/GPU predict normalize."""
    rng = np.random.default_rng(12)
    X = rng.standard_normal((512, 13), dtype=np.float32)
    X[::13, 0] = np.nan
    X[::5, 4] = -1.25
    X_cpu = torch.from_numpy(X)
    X_gpu = X_cpu.cuda()
    ref = M.CellEmbedder.stats(X_gpu[None])
    got = M.CellEmbedder.stats_streaming(X_cpu, "cuda", offload_sorted=True, compute_r_train=True, r_train_cpu=False)
    assert got["sorted"].device.type == "cpu"
    assert got["r_train"].device.type == "cuda"
    assert got["mean"].device.type == "cuda"
    Xq = torch.randn(1, 37, 13, device="cuda")
    z0, r0, n0 = M.CellEmbedder._normalize_plain(Xq, ref)
    z1, r1, n1 = M.CellEmbedder._normalize_plain(Xq, got)
    torch.testing.assert_close(z1, z0, rtol=0, atol=0)
    torch.testing.assert_close(r1, r0, rtol=0, atol=0)
    torch.testing.assert_close(n1, n0, rtol=0, atol=0)
    pt = PermutedTable(X_cpu, torch.arange(13, device="cuda")[None], device="cuda")
    assert pt.is_cuda and pt.rows(slice(5, 20)).device.type == "cuda"


@triton_gpu
@pytest.mark.parametrize("E", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_block_kernels_match_reference(E, dtype):
    torch.manual_seed(0)
    M_rows, H_heads = 137, 4
    D = E // H_heads
    eps = torch.finfo(torch.float32).eps
    x = torch.randn(M_rows, E, device="cuda", dtype=dtype)
    o = torch.randn(M_rows, E, device="cuda", dtype=dtype)
    out_lin = torch.nn.Linear(E, E, bias=False, device="cuda", dtype=dtype)
    fc1 = torch.nn.Linear(E, 2 * E, bias=False, device="cuda", dtype=dtype)
    fc2 = torch.nn.Linear(2 * E, E, bias=False, device="cuda", dtype=dtype)
    with torch.inference_mode():
        # out_res_rmsnorm
        x_ref = x + out_lin(o)
        nx_ref = F.rms_norm(x_ref.float(), (E,), None, eps).to(dtype)
        x_tri, nx_tri = T.out_res_rmsnorm(o, x, out_lin, eps)
        tol = 1e-2 if dtype == torch.float16 else 4e-2
        torch.testing.assert_close(x_tri, x_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(nx_tri, nx_ref, rtol=tol, atol=tol)

        # mlp_res_rmsnorm
        x2_ref = x_ref + fc2(F.gelu(fc1(nx_ref)))
        nx2_ref = F.rms_norm(x2_ref.float(), (E,), None, eps).to(dtype)
        x2_tri, nx2_tri = T.mlp_res_rmsnorm(nx_ref, x_ref, fc1, fc2, eps, do_norm=True)
        torch.testing.assert_close(x2_tri, x2_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(nx2_tri, nx2_ref, rtol=tol, atol=tol)

        # bcast_attn_k4 + rope_perm_kv
        m, N = 29, 73
        kvq = torch.randn(m, N, 3 * E, device="cuda", dtype=dtype)
        ks = torch.randn(N, H_heads, 4, D, device="cuda", dtype=dtype)
        vs = torch.randn(N, H_heads, 4, D, device="cuda", dtype=dtype)
        cos, sin = L.rope_tables(m, D, 10000.0, torch.float32, torch.device("cuda"), False)
        cos, sin = cos.contiguous(), sin.contiguous()

        q_b = kvq[:, :, 2 * E:].view(m, N, H_heads, D).permute(1, 2, 0, 3)
        o_ref = F.scaled_dot_product_attention(q_b, ks, vs).transpose(1, 2).reshape(N, m, E).transpose(0, 1)
        o_tri = T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E)
        torch.testing.assert_close(o_tri, o_ref, rtol=tol, atol=tol)

        q_rot = L.apply_rope_tables(q_b, (cos.to(dtype), sin.to(dtype)), interleaved=True)
        o_r_ref = F.scaled_dot_product_attention(q_rot, ks, vs).transpose(1, 2).reshape(N, m, E).transpose(0, 1)
        o_r_tri = T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, cos=cos, sin=sin)
        torch.testing.assert_close(o_r_tri, o_r_ref, rtol=tol, atol=tol)

        k_out = torch.empty(N, H_heads, m, D, device="cuda", dtype=dtype)
        v_out = torch.empty(N, H_heads, m, D, device="cuda", dtype=dtype)
        T.rope_perm_kv(kvq, cos, sin, k_out, v_out, 0, E)
        k_ref = L.apply_rope_tables(kvq[:, :, :E].view(m, N, H_heads, D).permute(1, 2, 0, 3),
                                    (cos.to(dtype), sin.to(dtype)), interleaved=True)
        v_ref = kvq[:, :, E:2 * E].view(m, N, H_heads, D).permute(1, 2, 0, 3)
        torch.testing.assert_close(k_out, k_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(v_out, v_ref, rtol=0, atol=0)


@triton_gpu
@pytest.mark.parametrize("m", [19, 1050])
def test_e2e_streaming_triton_and_lse_match_legacy_gpu(monkeypatch, m):
    """End-to-end streaming fit + predict (both normal m and wide m > 1024) matches legacy eager path."""
    torch.manual_seed(7)
    model = LightPFN(_cfg(col_dim=64)).eval()
    rng = np.random.default_rng(7)
    n = 160 if m < 100 else 96
    X = rng.standard_normal((n, m), dtype=np.float32)
    X[::11, 0] = np.nan
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xt = rng.standard_normal((24, m), dtype=np.float32)

    monkeypatch.setattr(LightPFN, "_stream_buf_limit", staticmethod(lambda device: 0))
    monkeypatch.setattr(M, "ICL_STREAM_BYTES", 0)
    monkeypatch.setattr(SK, "BIG_TABLE_CELLS", 1)
    monkeypatch.setattr(L, "ICL_CHUNK_MIN_ROWS", 16)

    kw = dict(model=model, device="cuda", precision="fp16", n_estimators=2, max_context=n,
              batch_cells=n * m, chunk_cells=4096)
    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "triton,streamattn,rtrain,offloadsorted,hostx")
    p_ref = LightPFNClassifier(**kw).fit(X, y).predict_proba(Xt)

    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "")
    p_fast = LightPFNClassifier(**kw).fit(X, y).predict_proba(Xt)
    np.testing.assert_allclose(p_fast, p_ref, rtol=0, atol=3e-3)

    # Also exercise host-backed X + CPU-offloaded sorted (spare=0)
    monkeypatch.setattr(SK, "cuda_spare_bytes", lambda device: 0)
    p_host = LightPFNClassifier(**kw).fit(X, y).predict_proba(Xt)
    np.testing.assert_allclose(p_host, p_ref, rtol=0, atol=3e-3)


@cuda
@pytest.mark.parametrize("spare", [None, 0])
@pytest.mark.parametrize("cache", [True, False])
def test_regressor_big_table_path_gpu(monkeypatch, spare, cache):
    """V15Regressor/LightPFNRegressor big-table path (PermutedTable, in-place IQR, context offload) matches reference."""
    torch.manual_seed(9)
    model = LightPFN(_cfg(col_dim=64, head="quantiles")).eval()
    rng = np.random.default_rng(9)
    X = rng.standard_normal((200, 8), dtype=np.float32)
    X[::15] *= 30.0
    X[3, 1] = np.nan
    y = np.nan_to_num(X[:, 0]) + 0.5 * X[:, 2] + 0.2 * rng.standard_normal(200)
    Xt = rng.standard_normal((32, 8), dtype=np.float32)

    kw = dict(model=model, device="cuda", n_estimators=4, precision="fp32", cache_context=cache,
              max_context=200, batch_cells=1600, query_rows=16)
    ref = LightPFNRegressor(**kw).fit(X, y)
    ref_mean = ref.predict(Xt)
    ref_q = ref.predict_quantiles(Xt, quantiles=[0.1, 0.5, 0.9])

    monkeypatch.setattr(REG, "BIG_TABLE_CELLS", 1)
    monkeypatch.setattr(M, "ICL_STREAM_BYTES", 0)
    if spare is not None:
        monkeypatch.setattr(REG, "cuda_spare_bytes", lambda device: spare)
    reg = LightPFNRegressor(**kw).fit(X, y)
    if cache and spare == 0:
        assert {c.dec_k.device.type for _, _, c in reg.regressor_.members_[:-1]} == {"cpu"}
    np.testing.assert_allclose(reg.predict(Xt), ref_mean, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(reg.predict_quantiles(Xt, quantiles=[0.1, 0.5, 0.9]), ref_q, rtol=1e-4, atol=1e-4)


@triton_gpu
@pytest.mark.parametrize("E", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_new_triton_cell_col_row_kernels_match_reference(E, dtype):
    """Verify kvproj_split, col_attn_out_res_rmsnorm, bcast_out_res_rmsnorm_k4, gather_attn_q4,
    strided 3D mlp_res_rmsnorm/add_rowvec_rmsnorm, and fused_cell_embed_zrn (num + cat)."""
    torch.manual_seed(42)
    Bm, N, H = 19, 137, 4
    D = E // H
    eps = torch.finfo(torch.float32).eps
    tol = 1e-2 if dtype == torch.float16 else 4e-2

    with torch.inference_mode():
        # Strided 3D slice (simulating buf[:, i:i+step] of (m, N_big, E))
        x_big = torch.randn(Bm, N + 41, E, device="cuda", dtype=dtype)
        nx_big = F.rms_norm(x_big.float(), (E,), None, eps).to(dtype)
        x = x_big[:, 13 : 13 + N]
        nx = nx_big[:, 13 : 13 + N]
        assert not x.is_contiguous() and x.stride(2) == 1

        # 1. kvproj_split & rmsnorm_3d on strided 3D, plus gelu_inplace
        nx_tri = T.rmsnorm_3d(x, eps)
        torch.testing.assert_close(nx_tri, nx, rtol=tol, atol=tol)
        g_in = torch.randn(N, E, device="cuda", dtype=dtype)
        g_ref = F.gelu(g_in)
        g_got = T.gelu_inplace(g_in.clone())
        torch.testing.assert_close(g_got, g_ref, rtol=tol, atol=tol)

        kv_lin = torch.nn.Linear(E, 2 * E, bias=False, device="cuda", dtype=dtype)
        k_buf = torch.empty(Bm, H, N, D, device="cuda", dtype=dtype)
        v_buf = torch.empty(Bm, H, N, D, device="cuda", dtype=dtype)
        T.kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)
        k_ref, v_ref = kv_lin(nx.contiguous()).chunk(2, dim=-1)
        k_ref = k_ref.view(Bm, N, H, D).transpose(1, 2)
        v_ref = v_ref.view(Bm, N, H, D).transpose(1, 2)
        torch.testing.assert_close(k_buf, k_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(v_buf, v_ref, rtol=tol, atol=tol)

        # 2. col_attn_out_res_rmsnorm on strided 3D
        LK = 64
        q_lin = torch.nn.Linear(E, E, bias=False, device="cuda", dtype=dtype)
        out_lin = torch.nn.Linear(E, E, bias=False, device="cuda", dtype=dtype)
        kh = torch.randn(Bm, H, LK, D, device="cuda", dtype=dtype)
        vh = torch.randn(Bm, H, LK, D, device="cuda", dtype=dtype)
        q_ref = q_lin(nx.contiguous()).view(Bm, N, H, D).transpose(1, 2)
        o_ref = F.scaled_dot_product_attention(q_ref, kh, vh).transpose(1, 2).reshape(Bm, N, E)
        x1_ref = x + out_lin(o_ref)
        nx1_ref = F.rms_norm(x1_ref.float(), (E,), None, eps).to(dtype)
        x1_tri = x.clone()
        nx1_tri = torch.empty_like(x1_tri)
        T.col_attn_out_res_rmsnorm(x, nx, kh, vh, q_lin, out_lin, eps, H, D, x_out=x1_tri, nx_out=nx1_tri)
        torch.testing.assert_close(x1_tri, x1_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(nx1_tri, nx1_ref, rtol=tol, atol=tol)

        # 3. strided 3D mlp_res_rmsnorm & add_rowvec_rmsnorm
        fc1 = torch.nn.Linear(E, 2 * E, bias=False, device="cuda", dtype=dtype)
        fc2 = torch.nn.Linear(2 * E, E, bias=False, device="cuda", dtype=dtype)
        x_m_big = x_big.clone()
        x_m = x_m_big[:, 13 : 13 + N]
        nx_m = nx.contiguous()
        x2_ref = x_m + fc2(F.gelu(fc1(nx_m)))
        nx2_ref = F.rms_norm(x2_ref.float(), (E,), None, eps).to(dtype)
        nx_out = torch.empty(Bm, N, E, device="cuda", dtype=dtype)
        T.mlp_res_rmsnorm(nx_m, x_m, fc1, fc2, eps, do_norm=True, x_out=x_m, nx_out=nx_out)
        torch.testing.assert_close(x_m, x2_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(nx_out, nx2_ref, rtol=tol, atol=tol)

        v_ne = torch.randn(N, E, device="cuda", dtype=dtype)
        xr_ref = x_m + v_ne[None]
        nxr_ref = F.rms_norm(xr_ref.float(), (E,), None, eps).to(dtype)
        T.add_rowvec_rmsnorm(x_m, v_ne, eps, do_rms=True, x_out=x_m, nx_out=nx_out)
        torch.testing.assert_close(x_m, xr_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(nx_out, nxr_ref, rtol=tol, atol=tol)

        # 4. bcast_out_res_rmsnorm_k4 (no RoPE + RoPE, strided x)
        kvq = torch.randn(Bm, N, 3 * E, device="cuda", dtype=dtype)
        ks = torch.randn(N, H, 4, D, device="cuda", dtype=dtype)
        vs = torch.randn(N, H, 4, D, device="cuda", dtype=dtype)
        cos, sin = L.rope_tables(Bm, D, 10000.0, torch.float32, torch.device("cuda"), False)
        cos, sin = cos.contiguous(), sin.contiguous()
        for use_rope in (False, True):
            q_b = kvq[:, :, 2 * E:].view(Bm, N, H, D).permute(1, 2, 0, 3)
            if use_rope:
                q_b = L.apply_rope_tables(q_b, (cos.to(dtype), sin.to(dtype)), interleaved=True)
            ob_ref = F.scaled_dot_product_attention(q_b, ks, vs).transpose(1, 2).reshape(N, Bm, E).transpose(0, 1)
            xb_ref = x + out_lin(ob_ref)
            nxb_ref = F.rms_norm(xb_ref.float(), (E,), None, eps).to(dtype)
            xb_big = x_big.clone()
            xb_sl = xb_big[:, 13 : 13 + N]
            nxb_out = torch.empty(Bm, N, E, device="cuda", dtype=dtype)
            T.bcast_out_res_rmsnorm_k4(
                kvq, ks, vs, xb_sl, out_lin, eps, q_col_off=2 * E,
                x_out=xb_sl, nx_out=nxb_out,
                cos=cos if use_rope else None, sin=sin if use_rope else None,
            )
            torch.testing.assert_close(xb_sl, xb_ref, rtol=tol, atol=tol)
            torch.testing.assert_close(nxb_out, nxb_ref, rtol=tol, atol=tol)

        # 5. gather_attn_q4 (HAS_SELF=False and HAS_SELF=True, incl. broadcast stride(0)==0)
        for has_self in (False, True):
            for bcast_s in (False, True):
                qs = torch.randn(1 if bcast_s else N, H, 4, D, device="cuda", dtype=dtype).expand(N, -1, -1, -1)
                ks_g = torch.randn(1 if bcast_s else N, H, 4, D, device="cuda", dtype=dtype).expand(N, -1, -1, -1) if has_self else None
                vs_g = torch.randn(1 if bcast_s else N, H, 4, D, device="cuda", dtype=dtype).expand(N, -1, -1, -1) if has_self else None
                k_c = kvq[:, :, :E].view(Bm, N, H, D).permute(1, 2, 0, 3)
                v_c = kvq[:, :, E : 2 * E].view(Bm, N, H, D).permute(1, 2, 0, 3)
                k_all = torch.cat([ks_g, k_c], dim=2) if has_self else k_c
                v_all = torch.cat([vs_g, v_c], dim=2) if has_self else v_c
                og_ref = F.scaled_dot_product_attention(qs, k_all, v_all).transpose(1, 2).reshape(N, 4, E)
                og_tri = T.gather_attn_q4(qs, kvq, k_col_off=0, v_col_off=E, ks=ks_g, vs=vs_g)
                torch.testing.assert_close(og_tri, og_ref, rtol=tol, atol=tol)

        # 6. fused_cell_embed_zrn (numeric & cat_adapter, bnme & bmne, lbl + rms)
        cfg = _cfg(col_dim=E, cat_adapter=True)
        cells = M.CellEmbedder(cfg).cuda().eval()
        # Non-identity cat weights so numerical vs categorical path is genuinely exercised
        cells.cat_freq.data.mul_(1.3).add_(0.2)
        cells.cat_fourier.weight.data.mul_(0.8).add_(0.05)
        B = 2
        X_in = torch.randn(B, N, Bm, device="cuda", dtype=torch.float32)
        X_in[:, ::9, 0] = float("nan")
        st = cells.stats(X_in)
        z, r, nan = cells.normalize(X_in, st)
        cat = torch.zeros(B, Bm, device="cuda", dtype=torch.bool)
        cat[:, ::3] = True
        catg = cells.group_mask(cat)
        lbl = torch.randn(B, N, E, device="cuda", dtype=dtype)
        with torch.autocast("cuda", dtype=dtype):
            for use_cat in (False, True):
                cg = catg if use_cat else None
                cm = cat if use_cat else None
                ref_bnme = cells.embed(*cells.grouped(X_in, st), catg=cg).to(dtype)
                got_bnme = T.fused_cell_embed_zrn(z, r, nan, cells, dtype, cat_mask=cm, layout="bnme")
                torch.testing.assert_close(got_bnme, ref_bnme, rtol=tol, atol=tol)

                got_bmne, nx_bmne = T.fused_cell_embed_zrn(
                    z, r, nan, cells, dtype, cat_mask=cm, lbl=lbl,
                    layout="bmne", eps_rms=eps, do_rms=True,
                )
                ref_bmne = (ref_bnme + lbl[:, :, None]).transpose(1, 2).reshape(B * Bm, N, E)
                ref_nx = F.rms_norm(ref_bmne.float(), (E,), None, eps).to(dtype)
                torch.testing.assert_close(got_bmne, ref_bmne, rtol=tol, atol=tol)
                torch.testing.assert_close(nx_bmne, ref_nx, rtol=tol, atol=tol)


@triton_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_icl_hedgehog_decoder_kernels_match_reference(dtype):
    """Verify split_softmax_scaling, kv_split_2d, res_add_rmsnorm_f32_f16, rmsnorm_f32_to_f16,
    lse_merge_inplace, hedgehog_build_state_kv/hedgehog_attend, and pack_reg_moments_v."""
    torch.manual_seed(43)
    B, L_seq, E, H = 2, 211, 512, 8
    D = E // H
    eps = torch.finfo(torch.float32).eps
    tol = 1e-2 if dtype == torch.float16 else 4e-2

    with torch.inference_mode():
        # 1. split_softmax_scaling + kv_split_2d
        scaling = L.SoftmaxScaling(H, D).cuda().eval()
        qkv = torch.randn(B, L_seq, 3 * E, device="cuda", dtype=dtype)
        q_tri = T.split_softmax_scaling(qkv[:, 17:190], scaling, n_keys=5000, q_col_off=0)
        with torch.autocast("cuda", dtype=dtype):
            q_ref = scaling(qkv[:, 17:190, :E].contiguous().view(B, 173, H, D).transpose(1, 2), 5000).to(dtype)
        torch.testing.assert_close(q_tri, q_ref, rtol=tol, atol=tol)

        k_tri, v_tri = T.kv_split_2d(qkv, H, D, k_col_off=E, v_col_off=2 * E)
        k_ref = qkv[:, :, E : 2 * E].contiguous().view(B, L_seq, H, D).transpose(1, 2)
        v_ref = qkv[:, :, 2 * E:].contiguous().view(B, L_seq, H, D).transpose(1, 2)
        torch.testing.assert_close(k_tri, k_ref, rtol=0, atol=0)
        torch.testing.assert_close(v_tri, v_ref, rtol=0, atol=0)

        # 2. res_add_rmsnorm_f32_f16 (exact fp32 residual!) & rmsnorm_f32_to_f16
        x_f32 = torch.randn(B, L_seq, E, device="cuda", dtype=torch.float32)
        delta = torch.randn(B, L_seq, E, device="cuda", dtype=dtype)
        x_ref = x_f32 + delta.float()
        nx_ref = F.rms_norm(x_ref, (E,), None, eps).to(dtype)
        x_got = x_f32.clone()
        x_got, nx_got = T.res_add_rmsnorm_f32_f16(x_got, delta, eps, do_norm=True)
        torch.testing.assert_close(x_got, x_ref, rtol=0, atol=0)
        torch.testing.assert_close(nx_got, nx_ref, rtol=tol, atol=tol)

        nx2_got = T.rmsnorm_f32_to_f16(x_f32, eps, dtype)
        nx2_ref = F.rms_norm(x_f32, (E,), None, eps).to(dtype)
        torch.testing.assert_close(nx2_got, nx2_ref, rtol=tol, atol=tol)

        # 3. lse_merge_inplace
        o_acc = torch.randn(B, H, 64, D, device="cuda", dtype=torch.float32)
        l_acc = torch.randn(B, H, 64, device="cuda", dtype=torch.float32)
        o_c = torch.randn(B, H, 64, D, device="cuda", dtype=dtype)
        l_c = torch.randn(B, H, 64, device="cuda", dtype=torch.float32)
        alpha = torch.sigmoid(l_c - l_acc)[..., None]
        o_ref = o_acc + alpha * (o_c.float() - o_acc)
        l_ref = torch.logaddexp(l_acc, l_c)
        T.lse_merge_inplace(o_acc, l_acc, o_c, l_c)
        torch.testing.assert_close(o_acc, o_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(l_acc, l_ref, rtol=1e-5, atol=1e-5)

        # 4. Hedgehog build_state_kv + attend
        hh = L.HedgehogAttention(E, H, feat_dim=128).cuda().eval()
        nx_hh = torch.randn(B, L_seq, E, device="cuda", dtype=dtype)
        with torch.autocast("cuda", dtype=dtype):
            kv_raw = hh.kv(nx_hh)
            kvs_tri, km_tri = T.hedgehog_build_state_kv(kv_raw, hh)
            q_raw = hh.q(nx_hh)
            o_tri = T.hedgehog_attend(q_raw, hh, kvs_tri, km_tri)
            # Reference via PyTorch _phi in exact fp32 (as HedgehogAttention.build_state / attend_state)
            with torch.autocast("cuda", enabled=False):
                k_h, v_h = (hh.split(t) for t in kv_raw.chunk(2, dim=-1))
                phi_k = hh._phi(k_h)
                kvs_ref = torch.matmul(phi_k.transpose(-2, -1), v_h.float()) / L_seq
                km_ref = phi_k.mean(dim=2)
                phi_q = hh._phi(hh.split(q_raw))
                o_ref = (torch.matmul(phi_q, kvs_ref) / torch.matmul(phi_q, km_ref.unsqueeze(-1)).clamp_min(1e-6))
                o_ref = o_ref.to(dtype).transpose(1, 2).reshape(B, L_seq, E)
        torch.testing.assert_close(kvs_tri, kvs_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(km_tri, km_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(o_tri, o_ref, rtol=tol, atol=tol)

        # 5. pack_reg_moments_v
        zf = torch.randn(B, 513, device="cuda", dtype=torch.float32) * 3.0
        for head_dim in (64, 128):
            kc = min(30, (head_dim - 2) // 2)
            zmin, zmax = zf.amin(-1, keepdim=True), zf.amax(-1, keepdim=True)
            lo, hi = zmin.amin().clamp(-4.0, 4.0), zmax.amax().clamp(-4.0, 4.0)
            c = lo + (hi - lo) * torch.linspace(0.0, 1.0, kc, device="cuda", dtype=torch.float32)
            zabs = torch.maximum(zmin.abs(), zmax.abs())
            s1 = (zabs / 16384.0).clamp_min(1.0)
            s2 = (zabs.square() / 16384.0).clamp_min(1.0)
            dmax = torch.maximum((zmax - c[None, :]).abs(), (zmin - c[None, :]).abs())
            sc = (dmax / 16384.0).clamp_min(1.0)[:, None, :]
            sc2 = (dmax.square() / 16384.0).clamp_min(1.0)[:, None, :]
            v_tri = T.pack_reg_moments_v(zf, c, s1, s2, sc, sc2, head_dim, dtype)
            dz = zf[..., None] - c
            v_ref = torch.cat([zf[..., None] / s1[..., None], (zf * zf)[..., None] / s2[..., None],
                               dz / sc, (dz * dz) / sc2], -1)
            if v_ref.shape[-1] < head_dim:
                v_ref = F.pad(v_ref, (0, head_dim - v_ref.shape[-1]))
            torch.testing.assert_close(v_tri, v_ref.to(dtype), rtol=tol, atol=tol)


@cuda
def test_cat_permuter_gpu_matches_np():
    from lightpfn.views import fit_cat_permuter

    rng = np.random.default_rng(123)
    X = rng.standard_normal((256, 8), dtype=np.float32)
    X[:, 1] = rng.integers(0, 5, size=256).astype(np.float32)
    X[:, 4] = rng.integers(10, 22, size=256).astype(np.float32)
    X[::13, 1] = np.nan
    X[::17, 4] = np.nan
    cat = np.array([False, True, False, False, True, False, False, False])
    cp = fit_cat_permuter(X, cat, n_estimators=4, rng=np.random.default_rng(7))
    assert not cp.empty
    Xq = X[:64].copy()
    Xq[0, 1] = 999.0   # unseen high category
    Xq[1, 4] = -5.0    # unseen low category
    Xq[2, 1] = np.nan
    Xq_gpu = torch.from_numpy(Xq).cuda()
    for e in range(4):
        ref = cp.transform_np(Xq, e)
        got = cp.transform_gpu(Xq_gpu, e).cpu().numpy()
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        np.testing.assert_allclose(np.nan_to_num(got), np.nan_to_num(ref), rtol=0, atol=0)


@triton_gpu
@pytest.mark.parametrize("cache", [True, False])
def test_e2e_triton_all_cls_and_reg_cat_clipzero_gpu(monkeypatch, cache):
    """End-to-end parity of all new Triton paths + logical hub rotation + GPU CatCodePermuter + GPU clip_zero
    and predict_quantiles against legacy eager paths for both classification and regression."""
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    n, m = 320, 18
    X = rng.standard_normal((n, m), dtype=np.float32)
    X[::19, 0] *= 25.0  # trigger IQR4S
    X[::11, 2] = np.nan
    cat = np.zeros(m, dtype=bool)
    for c_col in (1, 5, 9, 14):
        X[:, c_col] = rng.integers(0, 7, size=n).astype(np.float32)
        cat[c_col] = True
    Xt = rng.standard_normal((48, m), dtype=np.float32)
    for c_col in (1, 5, 9, 14):
        Xt[:, c_col] = rng.integers(0, 8, size=48).astype(np.float32)  # includes unseen category 7

    # Classification (n=320 >> K=16 -> exercises multiple wrapped logical hub rotations!)
    y_cls = (np.nan_to_num(X[:, 0]) + 0.5 * X[:, 1] > 1.0).astype(int)
    model_cls = LightPFN(_cfg(col_dim=64, head="classification", icl_n_latents=16)).eval()
    monkeypatch.setattr(L, "ICL_CHUNK_MIN_ROWS", 32)
    monkeypatch.setenv("LIGHTPFN_ICL_ANCHORS", "16")
    kw_cls = dict(model=model_cls, device="cuda", precision="fp16", n_estimators=4, max_context=n,
                  cache_context=cache, batch_cells=n * m, chunk_cells=n * m)
    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "triton,iclchunk,sharestats,catscan")
    p_ref = LightPFNClassifier(**kw_cls).fit(X, y_cls, cat=cat).predict_proba(Xt)
    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "")
    monkeypatch.setenv("LIGHTPFN_TRITON_MIN_CELLS", "0")
    monkeypatch.setenv("LIGHTPFN_TRITON_MIN_ICL_TOKENS", "0")
    p_fast = LightPFNClassifier(**kw_cls).fit(X, y_cls, cat=cat).predict_proba(Xt)
    np.testing.assert_allclose(p_fast, p_ref, rtol=0, atol=5e-3)

    # Regression with non-negative targets (clip_zero=True) + categorical cols + IQR4S
    y_reg = np.maximum(0.0, np.nan_to_num(X[:, 0]) + 0.4 * X[:, 5] + 1.5 + 0.2 * rng.standard_normal(n))
    y_reg[::10] = 0.0
    model_reg = LightPFN(_cfg(col_dim=64, head="quantiles", icl_n_latents=16)).eval()
    kw_reg = dict(model=model_reg, device="cuda", precision="fp16", n_estimators=4, max_context=n,
                  cache_context=cache, batch_cells=n * m, chunk_cells=n * m, log_skew=1.0)
    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "triton,iclchunk,sharestats,catscan,gpured")
    r_ref = LightPFNRegressor(**kw_reg).fit(X, y_reg, cat=cat)
    m_ref, q_ref = r_ref.predict(Xt), r_ref.predict_quantiles(Xt)

    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "")
    r_fast = LightPFNRegressor(**kw_reg).fit(X, y_reg, cat=cat)
    assert r_fast.regressor_._clip_zero_
    m_fast, q_fast = r_fast.predict(Xt), r_fast.predict_quantiles(Xt)
    np.testing.assert_allclose(m_fast, m_ref, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(q_fast, q_ref, rtol=2e-2, atol=3e-2)
    # Exact consistency between GPU predict() and trapezoid(predict_quantiles()) under clip_zero=True
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    m_from_q = 0.001 * q_fast[:, 0] + integrate(q_fast, dx=0.001, axis=1) + 0.001 * q_fast[:, -1]
    np.testing.assert_allclose(m_fast, m_from_q, rtol=1e-10, atol=1e-10)


@triton_gpu
def test_triton_large_int64_strides():
    """Guard against int32 pointer overflow when m * stride_m exceeds INT32_MAX (> 4 GiB fp16 buffer)."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < (10 << 30):
        pytest.skip("requires >= 10 GiB free CUDA memory")
    m, N_big, N_sl, E, H, D = 18, 1_000_000, 64, 128, 4, 32
    assert (m - 1) * N_big * E > (1 << 31) - 1
    buf = torch.empty((m, N_big, E), device="cuda", dtype=torch.float16)
    try:
        xm = buf[:, :N_sl]  # strided slice with stride(0) = 128_000_000
        torch.manual_seed(99)
        x_ref = torch.randn((m, N_sl, E), device="cuda", dtype=torch.float16)
        xm.copy_(x_ref)
        eps = torch.finfo(torch.float32).eps
        with torch.inference_mode():
            nx = T.rmsnorm_3d(xm, eps)
            nx_ref = F.rms_norm(x_ref.float(), (E,), None, eps).to(torch.float16)
            torch.testing.assert_close(nx[-1], nx_ref[-1], rtol=1e-2, atol=1e-2)

            v = torch.randn((N_sl, E), device="cuda", dtype=torch.float16)
            T.add_rowvec_rmsnorm(xm, v, eps, do_rms=True, x_out=xm, nx_out=nx)
            x_ref = (x_ref.float() + v[None].float()).to(torch.float16)
            nx_ref = F.rms_norm(x_ref.float(), (E,), None, eps).to(torch.float16)
            torch.testing.assert_close(xm[-1], x_ref[-1], rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(nx[-1], nx_ref[-1], rtol=1e-2, atol=1e-2)

            fc1 = torch.nn.Linear(E, 256, bias=False, device="cuda", dtype=torch.float16)
            fc2 = torch.nn.Linear(256, E, bias=False, device="cuda", dtype=torch.float16)
            T.mlp_res_rmsnorm(nx, xm, fc1, fc2, eps, do_norm=True, x_out=xm, nx_out=nx)
            delta = fc2(F.gelu(fc1(nx_ref)))
            x_ref = (x_ref.float() + delta.float()).to(torch.float16)
            torch.testing.assert_close(xm[-1], x_ref[-1], rtol=2e-2, atol=2e-2)
    finally:
        del buf
        torch.cuda.empty_cache()


def test_triton_eager_fallbacks_exact_parity(monkeypatch):
    """Verify every public wrapper in _triton_ops has a working, exact PyTorch fallback (CPU-runnable)."""
    monkeypatch.setattr(T, "HAS_TRITON", False)
    torch.manual_seed(7)
    Bm, N, E, H = 5, 19, 64, 4
    D = E // H
    eps = torch.finfo(torch.float32).eps

    with torch.inference_mode():
        # Strided 3D tensors
        x_big = torch.randn(Bm, N + 7, E)
        x = x_big[:, 3 : 3 + N]
        nx_ref = F.rms_norm(x.float(), (E,), None, eps)
        nx = T.rmsnorm_3d(x, eps)
        torch.testing.assert_close(nx, nx_ref, rtol=1e-5, atol=1e-5)

        # mlp_res_rmsnorm (contiguous + strided in-place)
        fc1 = torch.nn.Linear(E, 2 * E, bias=False)
        fc2 = torch.nn.Linear(2 * E, E, bias=False)
        x_m = x.clone()
        nx_m = nx.clone()
        x_exp = x + fc2(F.gelu(fc1(nx)))
        nx_exp = F.rms_norm(x_exp.float(), (E,), None, eps)
        T.mlp_res_rmsnorm(nx_m, x_m, fc1, fc2, eps, do_norm=True, x_out=x_m, nx_out=nx_m)
        torch.testing.assert_close(x_m, x_exp, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(nx_m, nx_exp, rtol=1e-5, atol=1e-5)

        # out_res_rmsnorm, qproj_split, kvproj_split, out4d_res_rmsnorm, col_attn_out_res_rmsnorm
        q_lin = torch.nn.Linear(E, E, bias=False)
        kv_lin = torch.nn.Linear(E, 2 * E, bias=False)
        out_lin = torch.nn.Linear(E, E, bias=False)
        o_in = torch.randn(Bm, N, E)
        xo, nxo = T.out_res_rmsnorm(o_in, x.contiguous(), out_lin, eps)
        x_oref = x + out_lin(o_in)
        torch.testing.assert_close(xo, x_oref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(nxo, F.rms_norm(x_oref.float(), (E,), None, eps), rtol=1e-5, atol=1e-5)

        q_buf = torch.empty(Bm, H, N, D)
        T.qproj_split(nx, q_lin, q_buf, H, D)
        torch.testing.assert_close(q_buf, q_lin(nx).view(Bm, N, H, D).transpose(1, 2), rtol=1e-5, atol=1e-5)

        k_buf = torch.empty(Bm, H, N, D)
        v_buf = torch.empty(Bm, H, N, D)
        T.kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)
        kr, vr = kv_lin(nx).chunk(2, dim=-1)
        torch.testing.assert_close(k_buf, kr.view(Bm, N, H, D).transpose(1, 2), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(v_buf, vr.view(Bm, N, H, D).transpose(1, 2), rtol=1e-5, atol=1e-5)

        kh = torch.randn(Bm, H, 16, D)
        vh = torch.randn(Bm, H, 16, D)
        o4 = F.scaled_dot_product_attention(q_buf, kh, vh)
        x4 = x.clone()
        nx4 = torch.empty_like(x4)
        T.out4d_res_rmsnorm(o4, x4, out_lin, eps, H, D, x_out=x4, nx_out=nx4)
        xc = x.clone()
        nxc = nx.clone()
        T.col_attn_out_res_rmsnorm(xc, nxc, kh, vh, q_lin, out_lin, eps, H, D, x_out=xc, nx_out=nxc)
        torch.testing.assert_close(xc, x4, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(nxc, nx4, rtol=1e-5, atol=1e-5)

        # bcast_attn_k4, bcast_out_res_rmsnorm_k4, gather_attn_q4, rope_perm_kv, add_rowvec_rmsnorm
        kvq = torch.randn(Bm, N, 3 * E)
        ks = torch.randn(N, H, 4, D)
        vs = torch.randn(N, H, 4, D)
        cos, sin = L.rope_tables(Bm, D, 10000.0, torch.float32, torch.device("cpu"), False)
        ob = T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, cos=cos, sin=sin)
        xb, nxb = T.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x.clone(), out_lin, eps, q_col_off=2 * E, cos=cos, sin=sin)
        torch.testing.assert_close(xb, x + out_lin(ob), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(nxb, F.rms_norm((x + out_lin(ob)).float(), (E,), None, eps), rtol=1e-5, atol=1e-5)

        qs = torch.randn(N, H, 4, D)
        og = T.gather_attn_q4(qs, kvq, k_col_off=0, v_col_off=E, ks=ks, vs=vs)
        k_g = torch.cat([ks, kvq[:, :, :E].view(Bm, N, H, D).permute(1, 2, 0, 3)], dim=2)
        v_g = torch.cat([vs, kvq[:, :, E : 2 * E].view(Bm, N, H, D).permute(1, 2, 0, 3)], dim=2)
        og_ref = F.scaled_dot_product_attention(qs, k_g, v_g).transpose(1, 2).reshape(N, 4, E)
        torch.testing.assert_close(og, og_ref, rtol=1e-5, atol=1e-5)

        kr_out = torch.empty(N, H, Bm, D)
        vr_out = torch.empty(N, H, Bm, D)
        T.rope_perm_kv(kvq, cos, sin, kr_out, vr_out, 0, E)
        k_raw = kvq[:, :, :E].view(Bm, N, H, D).permute(1, 2, 0, 3)
        torch.testing.assert_close(kr_out, L.apply_rope_tables(k_raw, (cos, sin), interleaved=True), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(vr_out, kvq[:, :, E : 2 * E].view(Bm, N, H, D).permute(1, 2, 0, 3), rtol=0, atol=0)

        v_row = torch.randn(N, E)
        xa, nxa = T.add_rowvec_rmsnorm(x.clone(), v_row, eps, do_rms=True)
        torch.testing.assert_close(xa, x + v_row[None], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(nxa, F.rms_norm((x + v_row[None]).float(), (E,), None, eps), rtol=1e-5, atol=1e-5)

        # fused_cell_embed_mne + fused_cell_embed_zrn (num + cat)
        cells = M.CellEmbedder(_cfg(col_dim=E)).eval()
        X_raw = torch.randn(2, N, Bm)
        st = cells.stats(X_raw)
        z, r, nan = cells.normalize(X_raw, st)
        cat_m = torch.tensor([[True, False, True, False, False], [False, True, False, False, True]])
        cg = cells.group_mask(cat_m)
        e_ref = cells.embed(*cells.grouped(X_raw, st), catg=cg)
        e_got = T.fused_cell_embed_zrn(z, r, nan, cells, torch.float32, cat_mask=cat_m, layout="bnme")
        torch.testing.assert_close(e_got, e_ref, rtol=1e-5, atol=1e-5)
        r_u16 = (r[0].clamp(0, 1) * 65535.0).round().to(torch.uint16)
        em_got = T.fused_cell_embed_mne(X_raw[0], r_u16, st["mean"][0], st["std"][0], None, cells, torch.float32)
        em_ref = cells.embed(*cells.grouped(X_raw, st))[0].transpose(0, 1)
        torch.testing.assert_close(em_got, em_ref, rtol=1e-3, atol=1e-3)

        # ICL / Hedgehog / LSE / Moments / GELU
        scaling = L.SoftmaxScaling(H, D).eval()
        qkv = torch.randn(2, N, 3 * E)
        qs_got = T.split_softmax_scaling(qkv, scaling, 500, q_col_off=0)
        qs_ref = scaling(qkv[:, :, :E].view(2, N, H, D).transpose(1, 2), 500)
        torch.testing.assert_close(qs_got, qs_ref, rtol=1e-5, atol=1e-5)

        k2, v2 = T.kv_split_2d(qkv, H, D, k_col_off=E, v_col_off=2 * E)
        torch.testing.assert_close(k2, qkv[:, :, E : 2 * E].view(2, N, H, D).transpose(1, 2), rtol=0, atol=0)
        torch.testing.assert_close(v2, qkv[:, :, 2 * E :].view(2, N, H, D).transpose(1, 2), rtol=0, atol=0)

        xf = torch.randn(2, N, E)
        df = torch.randn(2, N, E)
        xr = xf.clone()
        xr, nxr = T.res_add_rmsnorm_f32_f16(xr, df, eps, do_norm=True)
        torch.testing.assert_close(xr, xf + df, rtol=0, atol=0)
        torch.testing.assert_close(nxr, T.rmsnorm_f32_to_f16(xf + df, eps, torch.float32), rtol=1e-5, atol=1e-5)

        oa, la = torch.randn(2, H, 8, D), torch.randn(2, H, 8)
        oc, lc = torch.randn(2, H, 8, D), torch.randn(2, H, 8)
        oa_ref = oa + torch.sigmoid(lc - la)[..., None] * (oc - oa)
        la_ref = torch.logaddexp(la, lc)
        T.lse_merge_inplace(oa, la, oc, lc)
        torch.testing.assert_close(oa, oa_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(la, la_ref, rtol=1e-5, atol=1e-5)

        hh = L.HedgehogAttention(E, H, feat_dim=32).eval()
        kv_h = hh.kv(xf)
        kvs, km = T.hedgehog_build_state_kv(kv_h, hh)
        kvs_r, km_r = hh.build_state(xf)
        torch.testing.assert_close(kvs, kvs_r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(km, km_r, rtol=1e-5, atol=1e-5)
        o_hh = T.hedgehog_attend(hh.q(xf), hh, kvs, km)
        torch.testing.assert_close(hh.out(o_hh), hh.attend_state(xf, kvs_r, km_r), rtol=1e-5, atol=1e-5)

        zf = torch.randn(2, 31)
        c = torch.linspace(-2.0, 2.0, 6)
        s1 = torch.ones(2, 1)
        s2 = torch.ones(2, 1) * 2.0
        sc = torch.ones(2, 1, 6) * 1.5
        sc2 = torch.ones(2, 1, 6) * 3.0
        vp = T.pack_reg_moments_v(zf, c, s1, s2, sc, sc2, 16, torch.float32)
        assert vp.shape == (2, 31, 16) and torch.isfinite(vp).all()

        g_in = torch.randn(17, E)
        torch.testing.assert_close(T.gelu_inplace(g_in.clone()), F.gelu(g_in), rtol=1e-5, atol=1e-5)


def test_triton_runtime_failure_fallback_and_oom_propagation(monkeypatch):
    """Any non-OOM Triton compile/launch failure warns once, disables the kernel, and falls back to PyTorch;
    real CUDA OOM still propagates."""
    import warnings

    class _DummyTriton:
        @staticmethod
        def cdiv(a, b):
            return (a + b - 1) // b

    class _FailingKernel:
        def __init__(self, exc):
            self.exc = exc
            self.calls = 0

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self.calls += 1
                raise self.exc
            return _launch

    T.reset_broken()
    monkeypatch.setattr(T, "HAS_TRITON", True)
    monkeypatch.setattr(T, "triton", _DummyTriton)
    try:
        # 1. Non-OOM compile/resource error -> falls back cleanly, warns once, skips Triton thereafter
        fk = _FailingKernel(RuntimeError("OutOfResources: shared memory (98304 > 65536)"))
        monkeypatch.setattr(T, "_gelu_inplace_kernel", fk, raising=False)
        x = torch.randn(32, 64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got1 = T.gelu_inplace(x.clone())
            got2 = T.gelu_inplace(x.clone())
        assert fk.calls == 1
        assert T.is_broken("gelu_inplace")
        assert len(caught) == 1 and "gelu_inplace" in str(caught[0].message)
        torch.testing.assert_close(got1, F.gelu(x), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(got2, F.gelu(x), rtol=1e-5, atol=1e-5)

        # 2. Genuine CUDA OOM -> must propagate and NOT mark the kernel broken
        T.reset_broken()
        oom_k = _FailingKernel(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        monkeypatch.setattr(T, "_gelu_inplace_kernel", oom_k, raising=False)
        with pytest.raises(RuntimeError, match="out of memory"):
            T.gelu_inplace(x.clone())
        assert not T.is_broken("gelu_inplace")
    finally:
        T.reset_broken()


def test_triton_smem_caps_stream_limit_and_small_table_thresholds(monkeypatch):
    """Check T4 shared-memory stage cap, 24 GB vs 96 GB _stream_buf_limit, and small-table cold-start guards."""
    # T4 (SM 7.5, 64 KiB) -> stages capped to 1; RTX PRO 6000 (SM 12.0, 99 KiB) -> keeps stages=3
    monkeypatch.setattr(T, "_device_caps", lambda dev: ((7, 5), 65536))
    assert T._cap_stages(torch.device("cpu"), 3) == 1
    monkeypatch.setattr(T, "_device_caps", lambda dev: ((12, 0), 101376))
    assert T._cap_stages(torch.device("cpu"), 3) == 3

    # _stream_buf_limit: scales with spare VRAM (no fixed 40 GiB cap on 96 GB GPUs); legacy path under bufretry disabled.
    monkeypatch.delenv("LIGHTPFN_STREAM_BUF_BYTES", raising=False)
    monkeypatch.delenv("LIGHTPFN_STREAM_BUF_FRAC", raising=False)
    monkeypatch.setattr(M, "cuda_spare_bytes", lambda dev: 21 << 30)
    lim24 = M.LightPFN._stream_buf_limit(torch.device("cuda:0"))
    assert lim24 == int((21 << 30) * 0.8)
    monkeypatch.setattr(M, "cuda_spare_bytes", lambda dev: 92 << 30)
    lim96 = M.LightPFN._stream_buf_limit(torch.device("cuda:0"))
    assert lim96 == int((92 << 30) * 0.8) and lim96 > (40 << 30)

    # Small-table cold-start defaults and env overrides
    monkeypatch.delenv("LIGHTPFN_TRITON_MIN_CELLS", raising=False)
    monkeypatch.delenv("LIGHTPFN_TRITON_MIN_ICL_TOKENS", raising=False)
    assert T.triton_min_cells() == 131_072
    assert T.triton_min_icl_tokens() == 4096
    monkeypatch.setenv("LIGHTPFN_TRITON_MIN_CELLS", "0")
    monkeypatch.setenv("LIGHTPFN_TRITON_MIN_ICL_TOKENS", "512")
    assert T.triton_min_cells() == 0
    assert T.triton_min_icl_tokens() == 512


def test_triton_grid_dimensions_stay_within_cuda_limits(monkeypatch):
    """Every Triton kernel launch keeps gridDim.y <= 65535 (and never uses gridDim.z) even when Bm/m > 65535."""
    class _DummyTriton:
        @staticmethod
        def cdiv(a, b):
            return (a + b - 1) // b

    seen = {}

    def _recorder(name):
        class _K:
            def __getitem__(self, grid):
                seen[name] = grid
                return lambda *args, **kwargs: None
        return _K()

    T.reset_broken()
    monkeypatch.setattr(T, "HAS_TRITON", True)
    monkeypatch.setattr(T, "triton", _DummyTriton)
    monkeypatch.setattr(T, "_device_caps", lambda dev: ((8, 9), 101376))
    for kname in (
        "_mlp_res_rmsnorm_3d_kernel", "_qproj_split_kernel", "_kvproj_split_kernel",
        "_out4d_res_rmsnorm_kernel", "_col_attn_out_res_rmsnorm_kernel", "_bcast_attn_k4_kernel",
        "_bcast_out_res_rmsnorm_k4_kernel", "_rope_perm_kv_kernel", "_add_rowvec_rmsnorm_kernel",
        "_fused_cell_embed_kernel", "_fused_cell_embed_zrn_kernel", "_rmsnorm_3d_kernel",
        "_split_softmax_scaling_kernel", "_kv_split_2d_kernel", "_hedgehog_attend_kernel",
        "_hedgehog_build_state_partial_kernel", "_pack_reg_moments_v_kernel",
    ):
        monkeypatch.setattr(T, kname, _recorder(kname), raising=False)

    Bm, N, E, H = 70_000, 1, 64, 4
    D = E // H
    eps = torch.finfo(torch.float32).eps
    try:
        with torch.inference_mode():
            x_base = torch.zeros(Bm, 2, E, dtype=torch.float16)
            x = x_base[:, :N]  # strided 3D so mlp_res_rmsnorm takes the 3D kernel
            nx = torch.zeros(Bm, N, E, dtype=torch.float16)
            fc1 = torch.nn.Linear(E, 2 * E, bias=False).half()
            fc2 = torch.nn.Linear(2 * E, E, bias=False).half()
            q_lin = torch.nn.Linear(E, E, bias=False).half()
            kv_lin = torch.nn.Linear(E, 2 * E, bias=False).half()
            out_lin = torch.nn.Linear(E, E, bias=False).half()

            T.mlp_res_rmsnorm(nx, x, fc1, fc2, eps, do_norm=True, x_out=x, nx_out=nx)
            q_buf = torch.empty(Bm, H, N, D, dtype=torch.float16)
            k_buf = torch.empty(Bm, H, N, D, dtype=torch.float16)
            v_buf = torch.empty(Bm, H, N, D, dtype=torch.float16)
            T.qproj_split(nx, q_lin, q_buf, H, D)
            T.kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)
            T.out4d_res_rmsnorm(q_buf, x, out_lin, eps, H, D, x_out=x, nx_out=nx)
            kh = torch.zeros(Bm, H, 16, D, dtype=torch.float16)
            vh = torch.zeros(Bm, H, 16, D, dtype=torch.float16)
            T.col_attn_out_res_rmsnorm(x, nx, kh, vh, q_lin, out_lin, eps, H, D, x_out=x, nx_out=nx)

            kvq = torch.zeros(Bm, N, 3 * E, dtype=torch.float16)
            ks = torch.zeros(N, H, 4, D, dtype=torch.float16)
            vs = torch.zeros(N, H, 4, D, dtype=torch.float16)
            cos = torch.zeros(Bm, D // 2, dtype=torch.float32)
            sin = torch.zeros(Bm, D // 2, dtype=torch.float32)
            T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, out=nx, cos=cos, sin=sin)
            T.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x, out_lin, eps, q_col_off=2 * E, x_out=x, nx_out=nx, cos=cos, sin=sin)
            kr = torch.empty(N, H, Bm, D, dtype=torch.float16)
            vr = torch.empty(N, H, Bm, D, dtype=torch.float16)
            T.rope_perm_kv(kvq, cos, sin, kr, vr, 0, E)
            T.add_rowvec_rmsnorm(x, torch.zeros(N, E, dtype=torch.float16), eps, do_rms=True, x_out=x, nx_out=nx)
            T.rmsnorm_3d(x, eps, out=nx)

            cells = M.CellEmbedder(_cfg(col_dim=E)).eval()
            B_e, m_e = 8, 9_000  # B * m = 72_000 > 65_535
            X_s = torch.zeros(N, m_e, dtype=torch.float32)
            r_u16 = torch.zeros(N, m_e, dtype=torch.uint16)
            mu = torch.zeros(m_e, dtype=torch.float32)
            sd = torch.ones(m_e, dtype=torch.float32)
            perm = torch.arange(m_e).unsqueeze(0).expand(B_e, m_e).contiguous()
            out_e = torch.empty(B_e * m_e, N, E, dtype=torch.float16)
            T.fused_cell_embed_mne(X_s, r_u16, mu, sd, perm, cells, torch.float16, out_buf=out_e)
            z_e = torch.zeros(1, N, m_e, dtype=torch.float32)
            T.fused_cell_embed_zrn(z_e, z_e, z_e, cells, torch.float16, layout="mbne", out_buf=out_e, perm=perm)

        assert not T._BROKEN_KERNELS, f"Unexpected broken kernels: {T._BROKEN_KERNELS}"
        for name, grid in seen.items():
            assert 1 <= len(grid) <= 2, f"{name} used 3D grid {grid}"
            assert grid[0] <= (1 << 31) - 1, f"{name} gridDim.x overflow: {grid}"
            if len(grid) == 2:
                assert grid[1] <= 65535, f"{name} gridDim.y exceeds CUDA 65535 limit: {grid}"
    finally:
        T.reset_broken()


def test_triton_eager_fallbacks_fp16_weights_uint16_and_large_batch(monkeypatch):
    """Eager fallbacks work with fp16 shared views, uint16 ranks on CUDA, and batch > 65535 (issue #5)."""
    from lightpfn.precision import shared_fp16_view

    monkeypatch.setattr(T, "HAS_TRITON", False)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(13)
        E, B, N, m = 64, 2, 7, 9
        cells_fp32 = M.CellEmbedder(_cfg(col_dim=E)).eval().to(dev)
        cells_fp16 = shared_fp16_view(cells_fp32)
        assert cells_fp16.fourier.weight.dtype == torch.float16
        X_raw = torch.randn(1, N, m, device=dev, dtype=torch.float32)
        st = cells_fp32.stats(X_raw, compute_r_train=True)
        z, r, nan = cells_fp32._normalize_plain(X_raw, st)
        perm = torch.stack([torch.arange(m, device=dev), torch.arange(m - 1, -1, -1, device=dev)], dim=0)
        cat_m = torch.zeros(B, m, device=dev, dtype=torch.bool)
        cat_m[:, ::3] = True
        lbl = torch.randn(B, N, E, device=dev, dtype=torch.float16)

        with torch.inference_mode():
            # Test both with autocast disabled (exact issue #5 scenario) and with fp16 weights.
            out_zrn_num, nx_zrn = T.fused_cell_embed_zrn(
                z, r, nan, cells_fp16, torch.float16, lbl=lbl, layout="mbne", do_rms=True, perm=perm,
            )
            assert out_zrn_num.shape == (m * B, N, E) and out_zrn_num.dtype == torch.float16
            assert torch.isfinite(out_zrn_num).all() and torch.isfinite(nx_zrn).all()

            out_zrn_cat = T.fused_cell_embed_zrn(
                z, r, nan, cells_fp16, torch.float16, cat_mask=cat_m, layout="bnme", perm=perm,
            )
            assert out_zrn_cat.shape == (B, N, m, E) and torch.isfinite(out_zrn_cat).all()

            # Compare against fp32 reference CellEmbedder
            X_perm = torch.stack([X_raw[0, :, perm[0]], X_raw[0, :, perm[1]]], dim=0)
            st_p = cells_fp32.stats(X_perm)
            cg = cells_fp32.group_mask(cat_m)
            ref_cat = cells_fp32.embed(*cells_fp32.grouped(X_perm, st_p), catg=cg).half()
            torch.testing.assert_close(out_zrn_cat, ref_cat, rtol=2e-2, atol=2e-2)

            # fused_cell_embed_mne with uint16 r_train on CPU and CUDA
            r_u16 = st["r_train"]
            assert r_u16.dtype == torch.uint16
            out_mne, nx_mne = T.fused_cell_embed_mne(
                X_raw[0], r_u16, st["mean"][0], st["std"][0], perm, cells_fp16, torch.float16,
                lbl=lbl, do_rms=True, layout="mbne",
            )
            assert out_mne.shape == (m * B, N, E) and torch.isfinite(out_mne).all() and torch.isfinite(nx_mne).all()
            torch.testing.assert_close(out_mne, out_zrn_num, rtol=2e-2, atol=2e-2)

            if dev == "cuda":
                # Batch > 65535 in eager col_attn_out_res_rmsnorm, bcast_attn_k4, gather_attn_q4
                Bm_big, N_s, H, D = 65_540, 2, 4, E // 4
                eps = torch.finfo(torch.float32).eps
                xc = torch.randn(Bm_big, N_s, E, device=dev, dtype=torch.float16)
                nxc = F.rms_norm(xc.float(), (E,), None, eps).half()
                kh = torch.randn(Bm_big, H, 16, D, device=dev, dtype=torch.float16)
                vh = torch.randn(Bm_big, H, 16, D, device=dev, dtype=torch.float16)
                ql = torch.nn.Linear(E, E, bias=False, device=dev, dtype=torch.float16)
                ol = torch.nn.Linear(E, E, bias=False, device=dev, dtype=torch.float16)
                xo, nxo = T.col_attn_out_res_rmsnorm(xc.clone(), nxc.clone(), kh, vh, ql, ol, eps, H, D)
                assert xo.shape == (Bm_big, N_s, E) and torch.isfinite(xo).all() and torch.isfinite(nxo).all()

                # N > 65535 in eager bcast_attn_k4 and gather_attn_q4
                m_s = 2
                kvq = torch.randn(m_s, Bm_big, 3 * E, device=dev, dtype=torch.float16)
                ks = torch.randn(Bm_big, H, 4, D, device=dev, dtype=torch.float16)
                vs = torch.randn(Bm_big, H, 4, D, device=dev, dtype=torch.float16)
                ob = T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E)
                assert ob.shape == (m_s, Bm_big, E) and torch.isfinite(ob).all()
                qs = torch.randn(Bm_big, H, 4, D, device=dev, dtype=torch.float16)
                og = T.gather_attn_q4(qs, kvq, k_col_off=0, v_col_off=E, ks=ks, vs=vs)
                assert og.shape == (Bm_big, 4, E) and torch.isfinite(og).all()


@triton_gpu
def test_triton_wide_grid_over_65535_gpu():
    """All wide-table Triton kernels run with Bm/m/B*T_sub > 65535 without launch failure and match reference."""
    import warnings

    T.reset_broken()
    torch.manual_seed(42)
    Bm, N, E, H = 65_540, 2, 64, 4
    D = E // H
    eps = torch.finfo(torch.float32).eps
    idx = [0, 1, 65_534, 65_535, 65_536, Bm - 1]

    with warnings.catch_warnings(record=True) as caught, torch.inference_mode():
        warnings.simplefilter("always")
        x_base = torch.randn(Bm, N + 2, E, device="cuda", dtype=torch.float16)
        x = x_base[:, :N]  # strided 3D
        nx = T.rmsnorm_3d(x, eps)
        nx_ref = F.rms_norm(x[idx].float(), (E,), None, eps).half()
        torch.testing.assert_close(nx[idx], nx_ref, rtol=1e-2, atol=1e-2)

        fc1 = torch.nn.Linear(E, 2 * E, bias=False, device="cuda", dtype=torch.float16)
        fc2 = torch.nn.Linear(2 * E, E, bias=False, device="cuda", dtype=torch.float16)
        nx_m = nx.clone()
        x_m_strided = x_base.clone()[:, :N]
        T.mlp_res_rmsnorm(nx_m, x_m_strided, fc1, fc2, eps, do_norm=True, x_out=x_m_strided, nx_out=nx_m)
        x_ref = (x[idx].float() + fc2(F.gelu(fc1(nx[idx]).float()).half()).float()).half()
        torch.testing.assert_close(x_m_strided[idx], x_ref, rtol=2e-2, atol=2e-2)

        q_lin = torch.nn.Linear(E, E, bias=False, device="cuda", dtype=torch.float16)
        kv_lin = torch.nn.Linear(E, 2 * E, bias=False, device="cuda", dtype=torch.float16)
        out_lin = torch.nn.Linear(E, E, bias=False, device="cuda", dtype=torch.float16)
        q_buf = torch.empty(Bm, H, N, D, device="cuda", dtype=torch.float16)
        k_buf = torch.empty(Bm, H, N, D, device="cuda", dtype=torch.float16)
        v_buf = torch.empty(Bm, H, N, D, device="cuda", dtype=torch.float16)
        T.qproj_split(nx, q_lin, q_buf, H, D)
        T.kvproj_split(nx, kv_lin, k_buf, v_buf, H, D)
        torch.testing.assert_close(q_buf[idx], q_lin(nx[idx]).view(len(idx), N, H, D).transpose(1, 2), rtol=1e-2, atol=1e-2)
        kr, vr = kv_lin(nx[idx]).chunk(2, dim=-1)
        torch.testing.assert_close(k_buf[idx], kr.view(len(idx), N, H, D).transpose(1, 2), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v_buf[idx], vr.view(len(idx), N, H, D).transpose(1, 2), rtol=1e-2, atol=1e-2)

        kh = torch.randn(Bm, H, 16, D, device="cuda", dtype=torch.float16)
        vh = torch.randn(Bm, H, 16, D, device="cuda", dtype=torch.float16)
        xc, nxc = x.contiguous(), nx.clone()
        T.col_attn_out_res_rmsnorm(xc, nxc, kh, vh, q_lin, out_lin, eps, H, D, x_out=xc, nx_out=nxc)
        o4_ref = F.scaled_dot_product_attention(q_buf[idx], kh[idx], vh[idx])
        xc_ref = (x[idx].float() + out_lin(o4_ref.transpose(1, 2).reshape(len(idx), N, E)).float()).half()
        torch.testing.assert_close(xc[idx], xc_ref, rtol=2e-2, atol=2e-2)

        o4_all = torch.randn(Bm, H, N, D, device="cuda", dtype=torch.float16)
        x4, nx4 = x.contiguous(), torch.empty_like(nx)
        T.out4d_res_rmsnorm(o4_all, x4, out_lin, eps, H, D, x_out=x4, nx_out=nx4)
        x4_ref = (x[idx].float() + out_lin(o4_all[idx].transpose(1, 2).reshape(len(idx), N, E)).float()).half()
        torch.testing.assert_close(x4[idx], x4_ref, rtol=2e-2, atol=2e-2)

        kvq = torch.randn(Bm, N, 3 * E, device="cuda", dtype=torch.float16)
        ks = torch.randn(N, H, 4, D, device="cuda", dtype=torch.float16)
        vs = torch.randn(N, H, 4, D, device="cuda", dtype=torch.float16)
        cos, sin = L.rope_tables(Bm, D, 10000.0, torch.float32, torch.device("cuda"), False)
        cos, sin = cos.contiguous(), sin.contiguous()
        xb, nxb = x.contiguous(), torch.empty_like(nx)
        T.bcast_out_res_rmsnorm_k4(kvq, ks, vs, xb, out_lin, eps, q_col_off=2 * E, x_out=xb, nx_out=nxb, cos=cos, sin=sin)
        ob_tri = T.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, cos=cos, sin=sin)
        xb_ref = (x[idx].float() + out_lin(ob_tri[idx]).float()).half()
        torch.testing.assert_close(xb[idx], xb_ref, rtol=2e-2, atol=2e-2)

        kr_out = torch.empty(N, H, Bm, D, device="cuda", dtype=torch.float16)
        vr_out = torch.empty(N, H, Bm, D, device="cuda", dtype=torch.float16)
        T.rope_perm_kv(kvq, cos, sin, kr_out, vr_out, 0, E)
        torch.testing.assert_close(vr_out[:, :, idx], kvq[idx, :, E : 2 * E].view(len(idx), N, H, D).permute(1, 2, 0, 3), rtol=0, atol=0)

        v_row = torch.randn(N, E, device="cuda", dtype=torch.float16)
        xa, nxa = x.contiguous(), torch.empty_like(nx)
        T.add_rowvec_rmsnorm(xa, v_row, eps, do_rms=True, x_out=xa, nx_out=nxa)
        torch.testing.assert_close(xa[idx], (x[idx].float() + v_row[None].float()).half(), rtol=1e-2, atol=1e-2)

        # fused_cell_embed_mne + fused_cell_embed_zrn with B * T_sub = 8 * 8200 = 65_600 > 65_535
        B_e, m_e = 8, 8_200
        cells = M.CellEmbedder(_cfg(col_dim=E)).eval().cuda()
        X_s = torch.randn(N, m_e, device="cuda", dtype=torch.float32)
        st = cells.stats(X_s[None], compute_r_train=True)
        z_e, r_e, nan_e = cells._normalize_plain(X_s[None], st)
        perm = torch.stack([torch.roll(torch.arange(m_e, device="cuda"), b) for b in range(B_e)], dim=0)
        lbl_e = torch.randn(B_e, N, E, device="cuda", dtype=torch.float16)
        em_tri, em_nx = T.fused_cell_embed_mne(
            X_s, st["r_train"], st["mean"][0], st["std"][0], perm, cells, torch.float16,
            lbl=lbl_e, do_rms=True, layout="mbne",
        )
        ez_tri, ez_nx = T.fused_cell_embed_zrn(
            z_e, r_e, nan_e, cells, torch.float16, lbl=lbl_e, layout="mbne", do_rms=True, perm=perm,
        )
        assert em_tri.shape == (B_e * m_e, N, E) and torch.isfinite(em_tri).all() and torch.isfinite(em_nx).all()
        assert ez_tri.shape == (B_e * m_e, N, E) and torch.isfinite(ez_tri).all() and torch.isfinite(ez_nx).all()
        torch.testing.assert_close(em_tri[[0, 65_535, B_e * m_e - 1]], ez_tri[[0, 65_535, B_e * m_e - 1]], rtol=2e-2, atol=2e-2)

    assert not T._BROKEN_KERNELS, f"Kernels marked broken: {T._BROKEN_KERNELS}"
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], f"Unexpected warnings: {caught}"


@triton_gpu
def test_e2e_wide_table_max_features_none_gpu(monkeypatch):
    """End-to-end classifier (decomp + native) and regressor on wide 10k-feature tables with max_features=None."""
    import warnings

    T.reset_broken()
    torch.manual_seed(5)
    cls_model = LightPFN(_cfg(col_dim=64, head="classification")).eval()
    reg_model = LightPFN(_cfg(col_dim=64, head="quantiles")).eval()
    rng = np.random.default_rng(5)
    X_tr = rng.standard_normal((64, 10_000), dtype=np.float32)
    y_cls = rng.integers(0, 5, size=64)
    y_reg = rng.standard_normal(64).astype(np.float32)
    X_te = rng.standard_normal((16, 10_000), dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "")
        clf_tri = LightPFNClassifier(
            model=cls_model, device="cuda", n_estimators=8, random_state=0,
            max_features=None, multiclass="decomp", cache_context=True,
        ).fit(X_tr, y_cls)
        p_tri = clf_tri.predict_proba(X_te)

        clf_one = LightPFNClassifier(
            model=cls_model, device="cuda", n_estimators=8, random_state=0,
            max_features=None, multiclass="native", cache_context=False,
        ).fit(X_tr, y_cls)
        p_one = clf_one.predict_proba(X_te)

        reg_tri = LightPFNRegressor(
            model=reg_model, device="cuda", n_estimators=8, random_state=0, max_features=None,
        ).fit(X_tr, y_reg)
        y_tri = reg_tri.predict(X_te)

    assert not T._BROKEN_KERNELS, f"Kernels marked broken: {T._BROKEN_KERNELS}"
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], f"Unexpected warnings: {caught}"
    assert p_tri.shape == (16, 5) and np.isfinite(p_tri).all()
    assert p_one.shape == (16, 5) and np.isfinite(p_one).all()
    assert y_tri.shape == (16,) and np.isfinite(y_tri).all()

    monkeypatch.setenv("LIGHTPFN_FUSE_DISABLE", "triton")
    p_ref = LightPFNClassifier(
        model=cls_model, device="cuda", n_estimators=8, random_state=0,
        max_features=None, multiclass="decomp", cache_context=True,
    ).fit(X_tr, y_cls).predict_proba(X_te)
    y_ref = LightPFNRegressor(
        model=reg_model, device="cuda", n_estimators=8, random_state=0, max_features=None,
    ).fit(X_tr, y_reg).predict(X_te)
    np.testing.assert_allclose(p_tri, p_ref, rtol=0, atol=5e-3)
    np.testing.assert_allclose(y_tri, y_ref, rtol=1e-2, atol=5e-2)
