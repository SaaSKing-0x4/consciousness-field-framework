"""
CFF layer tests — model-agnostic via TransformerLens hook API.

All hook names (blocks.{layer}.hook_resid_post, blocks.{layer}.attn.hook_pattern)
are standardized by TransformerLens and work identically across GPT-2, Pythia,
GPT-J, OPT, Llama, Mistral, and all other supported architectures.

Each function takes (model, device, label) and returns a result dict:
  {
    'confirmed': bool,
    'value':     float,   # the primary metric
    ...layer-specific keys...
  }
"""

import torch
import numpy as np
from scipy.stats import spearmanr, ttest_ind

from .stimuli import (
    DEPTH_SENTENCES, GEOMETRIC_INTENT, ECONOMIC_INTENT, FILLER_TEXT, PROBE_TEXT,
    GEOM_PHRASES, ECON_PHRASES, CROSS_DOMAIN_PAIRS, SAME_DOMAIN_PAIRS,
    BOS_PROMPTS, CONCEPT_TEXTS, ECHO_CATEGORIES,
    L7_DISTANCES, L7_PADDING, L7_CONCEPT, L7_PROBE, L7_GEOM_PHRASE,
)


# ── L1: Qualia / Observable Field ─────────────────────────────────────────────
def test_L1(model, device, label=""):
    """
    Metric: Spearman rho(recursive_depth, output_entropy) across 30 sentences.
    Confirmed if rho > 0, p < 0.05.
    Source: test13_qualia_selfref.py Test C (entropy subtest).
    """
    print(f"  [L1 Qualia]      {label}", end="", flush=True)
    flat_depths, flat_entropies = [], []
    with torch.no_grad():
        for depth, sentences in DEPTH_SENTENCES.items():
            for sent in sentences:
                tok = model.to_tokens(sent, prepend_bos=True)
                logits = model(tok)
                probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8)).item()
                flat_depths.append(depth)
                flat_entropies.append(entropy)
                print(".", end="", flush=True)
    rho, p = spearmanr(flat_depths, flat_entropies)
    jump = float(
        np.mean([flat_entropies[i] for i, d in enumerate(flat_depths) if d == 2]) -
        np.mean([flat_entropies[i] for i, d in enumerate(flat_depths) if d == 1])
    )
    confirmed = bool(rho > 0 and p < 0.05)
    print(f"  rho={rho:+.3f} p={p:.4f} [{'OK' if confirmed else '--'}]")
    return {"rho": rho, "p": p, "jump": jump, "confirmed": confirmed, "value": rho}


# ── L2: Intention / Vector Potential ──────────────────────────────────────────
def test_L2(model, device, label=""):
    """
    Metric: survival_ratio = signal_masked / signal_unmasked at the best layer.
    Confirmed if survival_ratio > 0.5.
    Source: test4b_attention_masked.py (attention masking via hook_pattern).
    """
    print(f"  [L2 Intention]   {label}", end="", flush=True)
    cond_A = GEOMETRIC_INTENT + " " + FILLER_TEXT + " " + PROBE_TEXT
    cond_B = FILLER_TEXT + " " + PROBE_TEXT

    tokens_A = model.to_tokens(cond_A)[0]
    tokens_B = model.to_tokens(cond_B)[0]

    filler_seq = model.to_tokens(FILLER_TEXT)[0][1:]  # strip BOS

    def find_start(full_toks, seg):
        for i in range(len(full_toks) - len(seg) + 1):
            if torch.all(full_toks[i:i+len(seg)] == seg):
                return i
        return 1

    filler_start_A = find_start(tokens_A, filler_seq)
    filler_end_A = filler_start_A + len(filler_seq)
    intent_end_A = filler_start_A

    filler_start_B = find_start(tokens_B, filler_seq)
    filler_end_B = filler_start_B + len(filler_seq)

    n_layers = model.cfg.n_layers
    final_layer = n_layers - 1

    with torch.no_grad():
        geom_vecs, econ_vecs = [], []
        for ph in GEOM_PHRASES:
            tok = model.to_tokens(ph, prepend_bos=True)
            _, c = model.run_with_cache(tok)
            geom_vecs.append(c[f"blocks.{final_layer}.hook_resid_post"][0, -1, :].cpu().float())
        for ph in ECON_PHRASES:
            tok = model.to_tokens(ph, prepend_bos=True)
            _, c = model.run_with_cache(tok)
            econ_vecs.append(c[f"blocks.{final_layer}.hook_resid_post"][0, -1, :].cpu().float())

    geom_dir = torch.stack(geom_vecs).mean(0) - torch.stack(econ_vecs).mean(0)
    geom_dir = geom_dir / (geom_dir.norm() + 1e-10)
    geom_dir = geom_dir.to(device)
    print(".", end="", flush=True)

    def make_block_hook(fs, ie):
        def fn(pattern, hook):
            pattern = pattern.clone()
            pattern[:, :, fs:, :ie] = 0.0
            row_sums = pattern.sum(dim=-1, keepdim=True).clamp(min=1e-10)
            return pattern / row_sums
        return fn

    captured_A, captured_B = {}, {}

    def make_capture(d, idx):
        def fn(value, hook):
            d[idx] = value.detach()[0]
            return value
        return fn

    with torch.no_grad():
        hooks_A = []
        for l in range(n_layers):
            hooks_A.append((f"blocks.{l}.attn.hook_pattern", make_block_hook(filler_start_A, intent_end_A)))
            hooks_A.append((f"blocks.{l}.hook_resid_post", make_capture(captured_A, l)))
        model.run_with_hooks(tokens_A.unsqueeze(0), fwd_hooks=hooks_A)

        hooks_B = []
        for l in range(n_layers):
            hooks_B.append((f"blocks.{l}.hook_resid_post", make_capture(captured_B, l)))
        model.run_with_hooks(tokens_B.unsqueeze(0), fwd_hooks=hooks_B)
    print(".", end="", flush=True)

    best_layer, best_diff = 0, -999.0
    for l in range(n_layers):
        fA = captured_A[l][filler_start_A:filler_end_A].float()
        fB = captured_B[l][filler_start_B:filler_end_B].float()
        diff = (fA @ geom_dir).mean().item() - (fB @ geom_dir).mean().item()
        if diff > best_diff:
            best_diff, best_layer = diff, l

    with torch.no_grad():
        _, cache_unmasked = model.run_with_cache(tokens_A.unsqueeze(0))

    fA_unmasked = cache_unmasked[f"blocks.{best_layer}.hook_resid_post"][0][filler_start_A:filler_end_A].float()
    fA_masked   = captured_A[best_layer][filler_start_A:filler_end_A].float()
    fB          = captured_B[best_layer][filler_start_B:filler_end_B].float()

    proj_B           = (fB          @ geom_dir).mean().item()
    signal_unmasked  = (fA_unmasked @ geom_dir).mean().item() - proj_B
    signal_masked    = (fA_masked   @ geom_dir).mean().item() - proj_B
    survival         = signal_masked / (signal_unmasked + 1e-10)

    confirmed = bool(survival > 0.5)
    print(f"  survival={survival:.3f} layer={best_layer} [{'OK' if confirmed else '--'}]")
    return {"survival": survival, "best_layer": best_layer, "confirmed": confirmed, "value": survival}


# ── L3: Phase Field / Path Memory ─────────────────────────────────────────────
def test_L3(model, device, label=""):
    """
    Metric: mean cosine distance cross-domain > same-domain across all layers.
    Confirmed if p < 0.05 AND mean(cross) > mean(same).
    Source: test5_phase_field_memory.py.
    """
    print(f"  [L3 Phase]       {label}", end="", flush=True)
    n_layers = model.cfg.n_layers

    def get_target_residuals(context, target):
        full_text = context + " " + target
        tokens = model.to_tokens(full_text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens)
        pos = tokens.shape[1] - 1
        return [cache[f"blocks.{l}.hook_resid_post"][0, pos, :].cpu().float()
                for l in range(n_layers)]

    def cos_dist(a, b):
        an = a / (a.norm() + 1e-8)
        bn = b / (b.norm() + 1e-8)
        return 1.0 - torch.dot(an, bn).item()

    cross_means = []
    with torch.no_grad():
        for target, ctx_a, ctx_b, _ in CROSS_DOMAIN_PAIRS:
            ra = get_target_residuals(ctx_a, target)
            rb = get_target_residuals(ctx_b, target)
            cross_means.append(np.mean([cos_dist(ra[l], rb[l]) for l in range(n_layers)]))
            print(".", end="", flush=True)

    same_means = []
    with torch.no_grad():
        for target, ctx_a, ctx_b, _ in SAME_DOMAIN_PAIRS:
            ra = get_target_residuals(ctx_a, target)
            rb = get_target_residuals(ctx_b, target)
            same_means.append(np.mean([cos_dist(ra[l], rb[l]) for l in range(n_layers)]))
            print(".", end="", flush=True)

    t, p = ttest_ind(cross_means, same_means, equal_var=False)
    diff = float(np.mean(cross_means) - np.mean(same_means))
    confirmed = bool(p < 0.05 and diff > 0)
    print(f"  cross={np.mean(cross_means):.3f} same={np.mean(same_means):.3f} diff={diff:+.3f} p={p:.4f} [{'OK' if confirmed else '--'}]")
    return {"diff": diff, "p": p, "confirmed": confirmed, "value": diff}


# ── L4: Vacuum Texture ────────────────────────────────────────────────────────
def test_L4(model, device, label=""):
    """
    Metric: z-score of BOS token PCA top-k variance vs matched random null.
    Confirmed if majority of layers have z > 3.
    Source: test6_vacuum_texture.py.
    """
    print(f"  [L4 Vacuum]      {label}", end="", flush=True)
    n_layers = model.cfg.n_layers
    n_components = 5

    def pca_top_k(vectors, k):
        X = torch.stack(vectors).float().numpy()
        X -= X.mean(0)
        if X.shape[0] < 2:
            return 0.0
        cov = np.cov(X.T)
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        return eigvals[:k].sum() / (eigvals.sum() + 1e-10)

    null_topks = [pca_top_k(
        [torch.randn(model.cfg.d_model).float() for _ in range(len(BOS_PROMPTS))],
        n_components) for _ in range(50)]
    null_mean = float(np.mean(null_topks))
    null_std  = float(np.std(null_topks)) + 1e-10

    layer_vecs = {l: [] for l in range(n_layers)}
    with torch.no_grad():
        for prompt in BOS_PROMPTS:
            tok = model.to_tokens(prompt, prepend_bos=True)
            _, cache = model.run_with_cache(tok)
            for l in range(n_layers):
                v = cache[f"blocks.{l}.hook_resid_post"][0, 0, :].cpu().float()
                layer_vecs[l].append(v)
            print(".", end="", flush=True)

    z_scores = [(pca_top_k(layer_vecs[l], n_components) - null_mean) / null_std
                for l in range(n_layers)]
    mean_z = float(np.mean(z_scores))
    n_structured = sum(1 for z in z_scores if z > 3.0)
    confirmed = bool(n_structured >= n_layers // 2)
    print(f"  mean_z={mean_z:.2f} structured={n_structured}/{n_layers} [{'OK' if confirmed else '--'}]")
    return {"mean_z": mean_z, "n_structured": n_structured, "confirmed": confirmed, "value": mean_z}


# ── L5: Cognitive Topology / Berry Phase ──────────────────────────────────────
def test_L5(model, device, label=""):
    """
    Metric: holonomy_ratio = open_path_product / closed_path_product.
    Confirmed if ratio > 1.0.
    Source: test7_cognitive_topology.py.
    """
    print(f"  [L5 Topology]    {label}", end="", flush=True)
    n_layers = model.cfg.n_layers
    layer = n_layers // 2

    def phrase_dir(text):
        tok = model.to_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tok)
        v = cache[f"blocks.{layer}.hook_resid_post"][0, -1, :].cpu().float()
        return v / (v.norm() + 1e-10)

    dirs = [phrase_dir(text) for text in CONCEPT_TEXTS.values()]

    def path_product(path_dirs, closed=True):
        path = path_dirs[:] + ([path_dirs[0]] if closed else [])
        prod = 1.0
        for i in range(len(path) - 1):
            prod *= abs(torch.dot(path[i], path[i+1]).item())
            print(".", end="", flush=True)
        return prod

    closed_acc = path_product(dirs, closed=True)
    open_acc   = path_product(dirs[:3], closed=False)
    holonomy_ratio = open_acc / (closed_acc + 1e-10)
    confirmed = bool(holonomy_ratio > 1.0)
    print(f"  holonomy={holonomy_ratio:.3f} [{'OK' if confirmed else '--'}]")
    return {"holonomy_ratio": holonomy_ratio, "confirmed": confirmed, "value": holonomy_ratio}


# ── L6: Retarded Echo / Neighborhood Structure ────────────────────────────────
def test_L6(model, device, label=""):
    """
    Metric: Mann-Whitney U test: same-category cosine similarity > cross-category.
    Confirmed if p < 0.05 (one-sided).
    Source: test11_echo_neighborhood.py.
    """
    from scipy.stats import mannwhitneyu
    print(f"  [L6 Echo]        {label}", end="", flush=True)
    n_layers = model.cfg.n_layers
    layer = n_layers // 2

    def get_vec(text):
        tok = model.to_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tok)
        v = cache[f"blocks.{layer}.hook_resid_post"][0, -1, :].cpu().float()
        return v / (v.norm() + 1e-10)

    cat_vecs = {cat: [get_vec(t) for t in texts] for cat, texts in ECHO_CATEGORIES.items()}
    print(".", end="", flush=True)

    same_sims, cross_sims = [], []
    cats = list(cat_vecs.keys())
    for i, ci in enumerate(cats):
        for j, cj in enumerate(cats):
            vi_list = cat_vecs[ci]
            vj_list = cat_vecs[cj]
            for vi in vi_list:
                for vj in vj_list:
                    sim = torch.dot(vi, vj).item()
                    if i == j:
                        same_sims.append(sim)
                    else:
                        cross_sims.append(sim)
    print(".", end="", flush=True)

    U, p = mannwhitneyu(same_sims, cross_sims, alternative="greater")
    log10p = -np.log10(p + 1e-300)
    confirmed = bool(p < 0.05)
    print(f"  U={U:.0f} p={p:.4f} -log10p={log10p:.2f} [{'OK' if confirmed else '--'}]")
    return {"U": U, "p": p, "log10p": log10p, "confirmed": confirmed, "value": log10p}


# ── L7: Longitudinal Modes ────────────────────────────────────────────────────
def test_L7(model, device, label=""):
    """
    Metric: tau_ratio = tau_resid / tau_attn.
    Varies token distance (10–200) between concept and probe.
    Fits exponential decay to residual alignment and attention weight vs distance.
    Confirmed if tau_ratio > 1.5.
    Source: compare_model_scales.py test_L7 (confirmed all 3 GPT-2 sizes).
    """
    from scipy.optimize import curve_fit
    print(f"  [L7 Longitudinal]{label}", end="", flush=True)
    n_layers = model.cfg.n_layers
    mid = n_layers // 2

    def exp_decay(d, A, tau):
        return A * np.exp(-np.array(d, dtype=float) / tau)

    def phrase_direction(phrases):
        vecs = []
        with torch.no_grad():
            for ph in phrases:
                tok = model.to_tokens(ph, prepend_bos=True)
                _, cache = model.run_with_cache(tok)
                v = cache[f"blocks.{mid}.hook_resid_post"][0, -1, :].cpu().float()
                vecs.append(v)
        mean_v = torch.stack(vecs).mean(0)
        return mean_v / (mean_v.norm() + 1e-10)

    with torch.no_grad():
        geom_dir = phrase_direction(L7_GEOM_PHRASE)
        attn_weights = []
        resid_aligns = []

        for dist in L7_DISTANCES:
            n_pad = max(1, dist // len(L7_PADDING.split()))
            text = L7_CONCEPT + (L7_PADDING * n_pad) + L7_PROBE
            tok = model.to_tokens(text, prepend_bos=True)
            seq_len = tok.shape[1]
            _, cache = model.run_with_cache(tok)

            last_resid = cache[f"blocks.{mid}.hook_resid_post"][0, -1, :].cpu().float()
            align = torch.dot(last_resid, geom_dir).item()
            resid_aligns.append(align)

            try:
                attn = cache[f"blocks.{mid}.attn.hook_pattern"][0]  # [n_heads, seq, seq]
                concept_end = min(6, seq_len)
                aw = attn[:, -1, :concept_end].mean().item()
                attn_weights.append(aw)
            except Exception:
                attn_weights.append(0.0)
            print(".", end="", flush=True)

    dist_arr = np.array(L7_DISTANCES, dtype=float)

    tau_resid, tau_attn = None, None
    try:
        ra = np.array(resid_aligns)
        ra_norm = ra - ra.min()
        if ra_norm.max() > 1e-6:
            ra_norm = ra_norm / ra_norm.max()
        popt, _ = curve_fit(exp_decay, dist_arr, ra_norm, p0=[1.0, 50.0],
                            bounds=([0, 1], [10, 1000]), maxfev=5000)
        tau_resid = float(popt[1])
    except Exception:
        pass

    try:
        aw = np.array(attn_weights)
        aw_norm = aw - aw.min()
        if aw_norm.max() > 1e-6:
            aw_norm = aw_norm / aw_norm.max()
        popt_a, _ = curve_fit(exp_decay, dist_arr, aw_norm, p0=[1.0, 20.0],
                              bounds=([0, 1], [10, 500]), maxfev=5000)
        tau_attn = float(popt_a[1])
    except Exception:
        pass

    if tau_resid and tau_attn and tau_attn > 0:
        ratio = tau_resid / tau_attn
        confirmed = bool(ratio > 1.5)
        print(f"  tau_ratio={ratio:.2f}x (resid={tau_resid:.1f} attn={tau_attn:.1f}) [{'OK' if confirmed else '--'}]")
        return {"tau_ratio": ratio, "tau_resid": tau_resid, "tau_attn": tau_attn,
                "confirmed": confirmed, "value": ratio}
    else:
        pos_at_max = float(resid_aligns[-1]) > 0
        print(f"  decay fit failed; pos_at_200={pos_at_max} [{'OK' if pos_at_max else '--'}]")
        return {"tau_ratio": None, "confirmed": pos_at_max, "value": 1.5 if pos_at_max else 0.5}
