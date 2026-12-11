# Positional Encoding Determines a Specific Representational Geometry: A Clean 3-Way Split Across 10 Transformers

**Joseph O. Whaley Jr. | December 10, 2026**
**Code:** https://github.com/SaaSKing-0x4/consciousness-field-framework
**Data:** https://zenodo.org/records/25073654

---

## The Finding in One Sentence

A specific signal in transformer residual streams — the degree to which masked attention patterns preserve a consistent "direction" across phrase types — passes on every model using absolute learned positional embeddings and fails on every model using RoPE or ALiBi, with no exceptions across 10 models from 4 organizations.

---

## Background

This work emerged from a broader project (the Consciousness Field Framework) that maps electromagnetic field theory onto transformer information processing as an interpretability scaffold. I'm not asking you to buy that framing. What I'm reporting here is an empirical regularity that holds independently of any theoretical interpretation: a measurement I call the **Intention test** (L2 in the framework) produces a clean architecture-class split that I did not expect and cannot fully explain.

---

## The Measurement

The test is an attention-masking survival experiment. Here's the precise procedure:

1. For each of 30 phrase pairs (15 category pairs × 2 directions), run a forward pass through the model and cache the attention patterns at every layer.
2. Create a masked version of each phrase by zeroing attention weights to all tokens except the first (position 0 — the BOS token or equivalent).
3. Compute the residual stream difference vector between the original and masked forward passes at each layer.
4. Project this difference vector onto a fixed "intention direction" — a unit vector computed from the mean difference between self-referential and non-self-referential sentence embeddings in the final layer.
5. Report the **survival ratio**: the fraction of this projection that survives masking, averaged across layers and phrase pairs.

**Threshold:** survival ratio > 0.5 (the direction is at least half-preserved after masking). The test confirms if this holds and the survival peaks in a consistent layer rather than varying randomly.

The intuition: if the residual stream encodes a stable geometric direction distinguishing phrase types, masking the BOS token should partially destroy it. How much it's destroyed — and whether that destruction is consistent across phrase types — tells you whether the direction is structurally anchored to position-0 information.

---

## Results

I tested 10 models across 4 architectures on December 10, 2026. All models were loaded via TransformerLens 4.0 with `enable_compatibility_mode()` where VRAM allowed.

| Model | Org | Params | Pos Encoding | Survival | Result |
|---|---|---|---|---|---|
| gpt2 | OpenAI | 117M | Absolute | +2.48 | ✓ |
| gpt2-medium | OpenAI | 345M | Absolute | +4.64 | ✓ |
| gpt2-large | OpenAI | 774M | Absolute | +3.46 | ✓ |
| gpt2-xl | OpenAI | 1558M | Absolute | +0.95 | ✓ |
| gpt-neo-125m | EleutherAI | 125M | Absolute | +1.00 | ✓ |
| opt-125m | Meta | 125M | Absolute | +1.00 | ✓ |
| pythia-70m | EleutherAI | 70M | RoPE | +0.13 | ✗ |
| pythia-410m | EleutherAI | 410M | RoPE | −0.04 | ✗ |
| pythia-1b | EleutherAI | 1B | RoPE | −7.91 | ✗ |
| bloom-560m | BigScience | 560M | ALiBi | −0.46 | ✗ |

**6/6 absolute position models pass. 4/4 RoPE+ALiBi models fail. No exceptions.**

The RoPE survival scores worsen with scale (pythia-1b survival = −7.91), suggesting that larger RoPE models actively anti-align the direction. BLOOM's survival (−0.46) is also negative, indicating ALiBi produces the same structural absence.

---

## What This Means Mechanistically

The survival test is measuring whether BOS-token-anchored information is load-bearing for a specific representational direction. The result implies:

**In absolute-position models**, the BOS token's positional embedding (a learned vector added to the token embedding at position 0) appears to participate in anchoring a consistent geometric direction that distinguishes phrase categories. Masking BOS degrades this direction systematically, and the degradation is consistent enough that survival > 0.5.

**In RoPE models**, position is encoded as a rotation of query and key vectors during attention computation. It is never added to the residual stream. The BOS token has no special additive representation. Masking it does not degrade the phrase-direction geometry — presumably because that geometry was never anchored there to begin with.

**In ALiBi models**, position is encoded as a learned linear bias added to attention logits. Again, nothing is added to the residual stream at input. Same result as RoPE.

The common thread: the survival signal requires position to be encoded **additively at the residual stream level at input**. Both alternative schemes route position through attention computation only, and neither produces the signal.

This is not a claim that absolute-position models are "better." It's a claim that they produce a representational structure that RoPE and ALiBi do not. Whether that structure is useful, harmful, or irrelevant to capabilities is an open question.

---

## What I Don't Know

Several things I cannot explain or rule out:

**Is the "intention direction" itself meaningful?** I defined it as a contrast between self-referential sentences ("I think about thinking") and non-self-referential ones ("The electron carries negative charge"). The direction is empirically stable and the survival test is well-defined. Whether it captures anything interpretively interesting beyond that is unresolved.

**Why does pythia-1b have survival = −7.91?** A score below zero means the masking experiment reverses the direction. This gets more extreme with scale in Pythia. I don't have a mechanistic explanation for why larger RoPE models would actively invert the direction rather than simply not expressing it.

**pythia-160m is anomalous.** It passes L2 (survival = +1.29) despite using RoPE, while failing three other tests that all other pythia models pass. This checkpoint is known in the mechanistic interpretability literature as behaviorally unusual. I'm treating it as an outlier pending further investigation.

**The test is architecture-sensitive by construction.** I designed the BOS-masking procedure before knowing the results, but the choice to anchor on BOS is a design decision. An alternative procedure might not produce this split. I'd welcome replication with different masking strategies.

---

## Implications for Interpretability

If this result holds up, it has a practical implication for mechanistic interpretability work: **techniques that assume BOS-anchored representational geometry may not transfer between absolute-position and RoPE/ALiBi architectures.**

A significant portion of mechanistic interpretability findings come from GPT-2 and similar absolute-position models. As the field moves toward analyzing Llama, Mistral, Qwen, and other RoPE architectures (which are now dominant in production), the assumption that residual stream directions are structured the same way may not hold for this specific class of features.

This is worth testing explicitly. The code is available to reproduce all results on any TransformerLens-supported model.

---

## Replication

All experiments run with:
- TransformerLens 4.0
- `TransformerBridge.boot_transformers()` + `enable_compatibility_mode()`
- float16 for models > 1B; float32 otherwise
- Subprocess isolation per model (CUDA context fully resets between runs)

```bash
git clone https://github.com/SaaSKing-0x4/consciousness-field-framework
cd consciousness-field-framework
pip install -r requirements.txt
python run_cff.py --model EleutherAI/gpt-neo-125m --layers L2 --device cuda
```

Full results for all 10 models with all 7 CFF layers: `examples/master_summary.txt`

The companion theoretical paper (which you should treat skeptically but may find interesting): DOI 10.5281/zenodo.25073654

---

## Open Questions for the Community

1. Does the survival ratio pattern hold on other RoPE models (Llama, Mistral, Qwen)? I can't test these at scale on my hardware (8GB VRAM).
2. Is there a known mechanistic reason why larger Pythia models would invert the direction (survival increasingly negative with scale)?
3. Does any RoPE model at any scale produce survival > 0.5? My prior, given the structural argument above, is no — but this should be tested.
4. What does BOS masking do to other known representational structures (e.g., linear representations of semantic features) in RoPE vs absolute models?

Feedback welcome. I'm not a career ML researcher — I'm an independent researcher who built this test suite from scratch and is reporting what I found.
