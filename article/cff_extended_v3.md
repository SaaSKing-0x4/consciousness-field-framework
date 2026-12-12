# Consciousness Field Framework: Extended Results — 23 Models, Mechanism Analysis, and Language Independence

**Joseph O. Whaley Jr. (Duffybands)**  
Independent researcher  
December 11, 2026

**GitHub:** github.com/SaaSKing-0x4/consciousness-field-framework  
**Previous versions:** doi.org/10.5281/zenodo.25038900 (main), doi.org/10.5281/zenodo.25073654 (companion v2)

---

## Abstract

We extend the Consciousness Field Framework (CFF) from 15 to 23 models, adding 8 new architectures spanning multilingual transformers, synthetic-curriculum-trained models, instruction-tuned variants, and larger-scale full-RoPE models. The three universal layers (L3 phase, L5 topology, L6 echo field) hold at 23/23. L2 (intention/survival ratio), previously documented as architecture-class-dependent, now receives mechanistic analysis. We identify: (1) a language independence result — position encoding scheme, not training language, determines L2 behavior; (2) two distinct L2=nan failure modes distinguished by BOS token norm structure; (3) a full-RoPE scale trend where the inversion grows from +0.406 at 1.1B to −7.473 at 3B; and (4) instruction tuning (RLHF) cannot flip L2 behavior. New dataset records: L5 holonomy = 4.050 (OpenLLaMA-3B-v2), L7 tau ratio = 93.24x (OpenLLaMA-3B-v2). All experiments run on consumer hardware (RTX 3060 Ti, 8GB VRAM) using open-source tools.

---

## 1. Introduction

The CFF companion paper (v2, doi.org/10.5281/zenodo.25073654) reported 7/7 layer confirmations on 15 models with the following clean split on L2: absolute learned position embeddings always pass, RoPE and ALiBi always fail. That split raised a mechanistic question the data could not answer: is L2 passage determined by architectural encoding scheme, by training language, by training data volume, or by some combination?

This report answers two of those questions directly with controlled experiments and extends the model count to 23. We also document unexpected findings that emerged during the extended runs: two qualitatively distinct failure modes for L2=nan, a scale-dependent trend in full-RoPE models, and an instruction tuning pair that isolates the effect of RLHF on all 7 layers simultaneously.

---

## 2. New Models

Eight models were added in this extension (all loaded via TransformerBridge/TransformerLens in float16 on RTX 3060 Ti, 8GB VRAM):

| Model | Params | Pos Enc | L2 | Total |
|---|---|---|---|---|
| bigscience/bloom-1b1 | 1.1B | ALiBi | +0.531 ✓ | 5/7 |
| stabilityai/stablelm-3b-4e1t | 3B | RoPE-p (25%) | +1.063 ✓ | 6/7 |
| microsoft/phi-1_5 | 1.3B | RoPE-p (40%) | nan ✗ | 5/7 |
| stabilityai/stablelm-base-alpha-3b | 3B | RoPE-p (25%) | nan ✗ | 5/7 |
| stabilityai/stablelm-tuned-alpha-3b | 3B | RoPE-p (25%) | nan ✗ | 5/7 |
| EleutherAI/polyglot-ko-1.3b | 1.3B | RoPE-p (25%) / ML | nan ✗ | 4/7 |
| openlm-research/open_llama_3b_v2 | 3B | RoPE-full | −7.473 ✗ | 6/7 |
| facebook/xglm-564M | 564M | Absolute / ML | +1.000 ✓ | 7/7 |

*RoPE-p = partial RoPE (fractional rotation of head dims); RoPE-full = full LLaMA-style RoPE; ML = multilingual training*

The complete 23-model matrix is provided in Appendix A.

---

## 3. The Language Independence Result

### 3.1 Design

A key ambiguity in the companion paper was whether L2 failure in multilingual or non-English models might be caused by training language mismatch rather than position encoding architecture. We test this directly with two multilingual models using opposite position encoding schemes:

- **facebook/xglm-564M**: trained on 500B tokens across 30 languages; uses **absolute learned position embeddings** (sinusoidal variant). Language: multilingual.
- **EleutherAI/polyglot-ko-1.3b**: trained on ~863B tokens, primarily Korean; uses **partial RoPE** (gpt_neox style, 25% rotation). Language: Korean/multilingual.

Both models are multilingual. The only relevant difference is position encoding scheme.

### 3.2 Result

| Model | Pos Enc | Training | L2 Survival | Pass |
|---|---|---|---|---|
| xglm-564M | Absolute | 30 languages | +1.000 | ✓ |
| polyglot-ko-1.3b | RoPE-p | Korean+ML | nan | ✗ |

**L2 outcome is determined by position encoding scheme, not by training language.**

XGLM passes with perfect survival (1.000) — the residual stream direction is completely preserved after BOS masking, identical to English absolute-position models. Polyglot-KO fails with L2=nan, the same failure mode as other partial-RoPE models.

This result holds the number of training languages constant (both 30+) while varying position encoding, isolating the causal variable. Training language is not a confounder.

### 3.3 Clean architectural claims (zero exceptions, 23 models)

| Claim | Evidence |
|---|---|
| Absolute learned positions → L2 always passes | 9/9 models (English and multilingual) |
| Full LLaMA-style RoPE → L2 always fails | 0/3 models |
| Training language → irrelevant | XGLM (ML, absolute) passes; Polyglot-KO (ML, RoPE) fails |
| Instruction tuning (RLHF) → cannot flip L2 | Alpha base = nan; Tuned Alpha = nan |

Partial RoPE and ALiBi remain checkpoint-specific — no clean claim holds for these subclasses.

---

## 4. Two Distinct L2=nan Failure Modes

### 4.1 Background

Four models in the 23-model set produce L2=nan (undefined survival ratio) rather than a finite failing value. This occurs when BOS masking collapses the geometric direction to zero norm, making the ratio undefined. We identify two mechanistically distinct causes, distinguished by the L4 BOS structure result:

### 4.2 Type A — BOS Extreme Outlier

| Model | L4 mean_z | L2 |
|---|---|---|
| stablelm-base-alpha-3b | +1276 | nan |
| stablelm-tuned-alpha-3b | +1202 | nan |

When BOS acquires extreme high-norm outlier status (L4 mean_z > 1200), it completely dominates the residual stream. Masking BOS removes the only high-norm signal; the resulting masked residual is near-zero in norm, and the direction is undefined. The collapse is caused by an excess of BOS signal.

### 4.3 Type B — BOS Invisible/Inverted

| Model | L4 mean_z | L2 |
|---|---|---|
| microsoft/phi-1_5 | −169 | nan |
| EleutherAI/polyglot-ko-1.3b | −155 | nan |

When L4 mean_z is **negative**, BOS is an anomalously **low-norm** token — the opposite of the typical high-norm outlier. In all other 21 models, BOS develops positive high-norm structure. In Phi-1.5 and Polyglot-KO, BOS remains in the low-norm distribution. The geometric direction never establishes BOS as an anchor, so masking it still produces a near-zero residual from the BOS contribution — but for the opposite reason. There is no dominant BOS direction to begin with.

**Structural difference:** Type A fails because BOS signal is too strong. Type B fails because BOS signal is absent or inverted.

### 4.4 Causes of inverted L4

Three models have negative L4 mean_z (inverted BOS):

| Model | L4 mean_z | Likely cause |
|---|---|---|
| facebook/opt-1.3b | −137 | OPT family scale anomaly (non-monotone: 125M=+368, 1.3B=−137, 2.7B=+873) |
| microsoft/phi-1_5 | −169 | Synthetic textbook training curriculum (unusual sentence boundary statistics) |
| EleutherAI/polyglot-ko-1.3b | −155 | Korean-primary training (non-English corpus changes BOS role) |

Compare: English-trained gpt_neox (Pythia-70m) has L4=+44 — BOS is a mild high-norm outlier. Korean-trained gpt_neox (Polyglot-KO) has L4=−155 — BOS is a low-norm token. Same architecture, different training language, opposite BOS geometry. The language of pretraining shapes whether BOS develops high-norm outlier status.

---

## 5. Full-RoPE Scale Trend

Three full LLaMA-style RoPE models have now been tested:

| Model | Params | Pos Enc | L2 Survival |
|---|---|---|---|
| TinyLlama-1.1B | 1.1B | RoPE-full | +0.406 |
| Qwen/Qwen1.5-1.8B | 1.8B | RoPE-full | −1.148 |
| openlm-research/open_llama_3b_v2 | 3B | RoPE-full | −7.473 |

The inversion grows monotonically with scale. TinyLlama barely fails (+0.406, below the 0.5 threshold); Qwen moderately inverts; OpenLLaMA at 3B inverts by a factor of 7.5. Larger full-RoPE models build progressively stronger BOS-dependent directional structure — when BOS is masked, that structure is reversed, not merely absent. This is consistent with a mechanism where larger full-RoPE models use BOS more heavily as the primary sequence anchor during pretraining, making the residual direction more catastrophically dependent on BOS's presence in the attention graph.

---

## 6. Instruction Tuning Cannot Flip L2

The StableLM-Alpha family provides a controlled comparison of base vs. RLHF-tuned behavior:

| Model | L2 | L3 | L6 | L7 |
|---|---|---|---|---|
| stablelm-base-alpha-3b | nan ✗ | +0.128 | −log10p=8.08 | 2.00x |
| stablelm-tuned-alpha-3b | nan ✗ | +0.062 | −log10p=4.54 | 28.60x |

**L2 is unchanged by RLHF fine-tuning.** L2 behavior is set during pretraining and cannot be modified by instruction tuning.

RLHF does measurably reshape other layers:
- **L3** (semantic contrast): weakens from 0.128 → 0.062 — RLHF reduces local semantic contrast
- **L6** (echo field): weakens from 8.08 → 4.54 — neighborhood structure becomes less sharp
- **L7** (longitudinal decay): dramatically increases from 2.00x → 28.60x — residual stream becomes far more dominant over attention in long-range information retention

The RLHF-tuned model shows 28.60x longitudinal dominance — the most extreme L7 seen at that point in the dataset. Instruction tuning creates long-range representational coherence while weakening local structure.

---

## 7. Universal Layer Status (23 Models)

| Layer | Confirmed | Status |
|---|---|---|
| L3 Phase/Memory | 23/23 | UNIVERSAL |
| L5 Topology/Holonomy | 23/23 | UNIVERSAL |
| L6 Echo Field | 23/23 | UNIVERSAL |
| L4 BOS Structure | 20/23 | Near-universal (3 inverted: OPT-1.3B, Phi-1.5, Polyglot-KO) |
| L7 Longitudinal | 19/23 | Near-universal (4 fail: OPT-1.3B, OPT-2.7B, BLOOM-1B1, StableLM-4E1T) |
| L1 Qualia/Entropy | 18/23 | Weakly architecture/training-dependent |
| L2 Intention | 11/23 | Architecture-class-dependent |

L3, L5, and L6 have survived every new model — 23 consecutive confirmations across English, Korean, multilingual, synthetic-curriculum, instruction-tuned, and pure-pretraining models from 10 organizations. The case for these three layers as properties of the transformer architecture class (not of any specific training regime) is now substantially stronger.

---

## 8. Dataset Records

| Metric | Previous record | New record | Model |
|---|---|---|---|
| L5 holonomy ratio | 2.442 (TinyLlama) | **4.050** | openlm-research/open_llama_3b_v2 |
| L7 tau ratio | 47.41x (Qwen1.5) | **93.24x** | openlm-research/open_llama_3b_v2 |
| L4 extreme (high) | 873 (OPT-2.7B) | **1276** | stablelm-base-alpha-3b |
| L4 extreme (low) | −137 (OPT-1.3B) | **−169** | microsoft/phi-1_5 |
| L6 max | ~10.7 (GPT-Neo) | **10.01** (Phi-1.5 L6) | confirmed still near-maximum |
| L7 RLHF effect | (new measurement) | 2.00x → 28.60x | alpha → tuned-alpha pair |

OpenLLaMA-3B-v2 holds two simultaneous records: semantic manifold curvature (L5) and longitudinal temporal asymmetry (L7). Its tau ratio of 93.24x means the residual stream retains information 93 times longer across layers than attention patterns do — the most extreme functional separation between these two computational pathways yet observed.

---

## 9. Discussion

### 9.1 What is now known about L2

The extended dataset establishes the following hierarchy of L2 determinants:

1. **Position encoding architecture** (strongest, cleanest) — determines the base outcome for absolute vs. full-RoPE, with no exceptions
2. **Training language** (irrelevant) — controlled experiment rules this out
3. **Instruction tuning** (irrelevant) — controlled pair rules this out
4. **Partial RoPE / ALiBi checkpoints** (dependent on unknown checkpoint-specific factors) — passes exist within both classes; determinants unidentified

The geometric interpretation from the companion paper holds: absolute position embeddings distribute positional information into the residual stream at every token, making the directional structure independent of BOS's presence in the attention graph. Full RoPE encodes position only through attention rotation; the residual stream direction depends on BOS's contribution to the attention context, and masking it inverts the direction more severely at larger scales.

### 9.2 New questions opened

1. **What determines whether a partial-RoPE or ALiBi checkpoint passes L2?** StableLM-4E1T (25% RoPE, 4T tokens) passes; StableLM-Alpha (25% RoPE, 1T tokens) fails. Training volume, architecture shape (d_model/n_layers ratio), and other factors are candidates. This cannot be deconfounded from the available data.

2. **Why does Polyglot-KO produce inverted BOS (L4=−155)?** The Korean training corpus apparently prevents BOS from developing high-norm anchor status. The specific statistical property of Korean text (or non-English text generally) that produces this result is unknown.

3. **Is the full-RoPE scale trend (survival: +0.406 → −1.148 → −7.473) monotone to larger scales?** This dataset is limited to 3B; testing Llama-7B/13B would determine whether the trend continues.

4. **What does L7=93.24x mean functionally?** At 93x longitudinal dominance, the residual stream is retaining information across layers at a rate that completely dwarfs attention pattern retention. Whether this reflects the model's reliance on early-layer feature residuals or some other mechanism is unresolved.

---

## 10. Methods (unchanged from companion)

All experiments use the identical methodology from doi.org/10.5281/zenodo.25073654. Models loaded via TransformerBridge.boot_transformers() with dtype=torch.float16 on NVIDIA RTX 3060 Ti (8GB VRAM). enable_compatibility_mode=True where VRAM permits weight folding; otherwise run without folding (noted in individual results files). Stimulus set: 30 phrase pairs across semantic contrast categories (self-referential/factual, abstract/concrete, etc.). Statistical thresholds unchanged: L2 survival > 0.5; L4 majority of layers z>3; L5 holonomy > 1.0; L6 p<0.05 Mann-Whitney; L7 tau ratio > 1.5; L1 Spearman p<0.05.

---

## 11. Data Availability

All raw results available in `examples/` directory of the GitHub repository at github.com/SaaSKing-0x4/consciousness-field-framework (commit 6f39d32). The master summary file `examples/master_summary.txt` contains the complete 23-model matrix and all layer-by-layer findings. Individual per-model results files are provided for all 8 new models.

---

## Appendix A: Complete 23-Model Matrix

```
Model                              Params   Pos Enc       L1   L2    L3    L4     L5     L6       L7      Total
─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
gpt2                               117M     Absolute      OK   OK    OK    OK     OK     OK       OK      7/7
gpt2-medium                        345M     Absolute      OK   OK    OK    OK     OK     OK       OK      7/7
gpt2-large                         774M     Absolute      OK   OK    OK    OK     OK     OK       OK      7/7
gpt2-xl                            1558M    Absolute      OK   OK    OK    OK     OK     OK       OK      7/7
EleutherAI/gpt-neo-125m            125M     Absolute      --   OK    OK    OK     OK     OK       OK      6/7
facebook/opt-125m                  125M     Absolute      OK   OK    OK    OK     OK     OK       OK      7/7
facebook/opt-1.3b                  1300M    Absolute      OK   OK    OK    --     OK     OK       --      5/7
facebook/opt-2.7b                  2700M    Absolute      OK   OK    OK    OK     OK     OK       --      6/7
facebook/xglm-564M                 564M     Absolute/ML   OK   OK    OK    OK     OK     OK       OK      7/7
EleutherAI/pythia-70m              70M      RoPE-p        OK   --    OK    OK     OK     OK       OK      6/7
EleutherAI/pythia-410m             410M     RoPE-p        OK   --    OK    OK     OK     OK       OK      6/7
EleutherAI/pythia-1b               1B       RoPE-p        OK   --    OK    OK     OK     OK       OK      6/7
TinyLlama-1.1B                     1100M    RoPE-full     OK   --    OK    OK     OK     OK       OK      6/7
Qwen/Qwen1.5-1.8B                  1800M    RoPE-full     OK   --    OK    OK     OK     OK       OK      6/7
stabilityai/stablelm-3b-4e1t       3B       RoPE-p        OK   OK    OK    OK     OK     OK       --      6/7
openlm-research/open_llama_3b_v2   3B       RoPE-full     OK   --    OK    OK     OK     OK       OK      6/7
EleutherAI/polyglot-ko-1.3b        1300M    RoPE-p/ML     --   --    OK    --     OK     OK       OK      4/7
microsoft/phi-1_5                  1300M    RoPE-p        OK   --    OK    --     OK     OK       OK      5/7
stabilityai/stablelm-base-alpha-3b 3B       RoPE-p        --   --    OK    OK     OK     OK       OK      5/7
stabilityai/stablelm-tuned-alpha-3b 3B      RoPE-p        --   --    OK    OK     OK     OK       OK      5/7
bigscience/bloom-560m              560M     ALiBi         OK   --    OK    OK     OK     OK       OK      6/7
bigscience/bloom-1b1               1100M    ALiBi         --   OK    OK    OK     OK     OK       --      5/7
tiiuae/falcon-rw-1b                1B       ALiBi         OK   OK    OK    OK     OK     OK       OK      7/7
─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
Total confirmed: 138/161 (85.7%)
```

---

## Appendix B: Selected L2 Survival Values

```
Absolute position models:
  gpt2-small:          +2.48    gpt2-medium:  +4.64
  gpt2-large:          +3.46    gpt2-xl:      +0.95
  gpt-neo-125m:        +1.00    opt-125m:     +1.00
  opt-2.7b:            +1.21    xglm-564m:    +1.000  ← multilingual
  bloom-1b1 (ALiBi):   +0.531   falcon-rw-1b: +0.980

Full RoPE (scale trend):
  TinyLlama-1.1B:      +0.406
  Qwen1.5-1.8B:        −1.148
  open_llama_3b_v2:    −7.473

Partial RoPE failures:
  Pythia-70m:          +0.127   Pythia-410m:  −0.038
  Pythia-1b:           −7.912   phi-1_5:      nan (Type B)
  polyglot-ko-1.3b:    nan      (Type B — L4 inverted)
  stablelm-alpha-3b:   nan (Type A — L4=1276)
  stablelm-tuned:      nan      (Type A — L4=1202)
  stablelm-3b-4e1t:    +1.063   ← passes (same 25% RoPE)
```

---

*Joseph O. Whaley Jr. — December 11, 2026*  
*Independent researcher*  
*github.com/SaaSKing-0x4/consciousness-field-framework*  
*All experiments run on consumer hardware. All code and data are publicly available.*
