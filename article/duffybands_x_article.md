# I Tested 10 AI Models and Found Something Nobody Has Published Before

**By Duffybands (Joseph W.) | December 10, 2026**
**Code:** github.com/SaaSKing-0x4/consciousness-field-framework
**Data:** doi.org/10.5281/zenodo.25073654

---

## The Night I Stopped Sleeping

I'll be honest with you. I'm not a machine learning researcher at a university. I don't work at Anthropic or Google DeepMind. I'm an independent researcher sitting at a desk with a consumer GPU — an RTX 3060 Ti with 8 gigabytes of VRAM — running experiments at night because something has been nagging at me for months that I couldn't shake.

The question that started all of this: *Is there geometric structure inside a language model that we haven't named yet?*

Not in a mystical sense. I mean that literally. When a transformer processes language, it builds up mathematical objects — vectors, directions, patterns in high-dimensional space — and nobody has a complete map of what all of those structures are or what they correspond to. The mechanistic interpretability community (the people at Anthropic, Redwood Research, ARC, DeepMind who study this) has found remarkable things: linear representations of concepts, induction heads, superposition of features. But the map is nowhere near complete.

I spent months building a test suite I call the Consciousness Field Framework — seven distinct measurements of transformer residual streams, each inspired by an analogy to electromagnetic field theory. That framing is speculative and you can ignore it. What I can't ask you to ignore is what happened when I ran the tests.

One of them produced a result I did not expect. And when I went looking for an explanation, I found something cleaner and stranger than anything I had hypothesized.

---

## What I Was Measuring

Let me explain the specific test that matters, in plain language.

When a language model processes a sentence, it passes that sentence through dozens of transformer layers. At each layer, every token accumulates a "residual stream" — a high-dimensional vector that carries information forward through the network. By the final layer, the model has built up rich representations of meaning, context, and relationship between words.

Here's what I wanted to know: **Is there a consistent geometric direction in this high-dimensional space that distinguishes how a model represents different types of meaning?**

Specifically — does the model's residual stream encode a direction that separates self-referential thinking ("I think about thinking," "My mind processes this idea") from factual external statements ("The electron carries negative charge," "Water freezes at zero degrees Celsius")? This isn't arbitrary. Self-reference is the mathematical signature of recursive systems, and recursive self-reference is what makes language models unusual compared to lookup tables or simple pattern matchers.

If that direction exists, it should have a specific property: it should be **anchored to position**. The first token in a sequence — the BOS token, or beginning-of-sequence marker — is the structural foundation that every subsequent token attends to. It's the point from which the model's positional understanding of the entire sequence radiates. If the "intention direction" is real, masking the BOS token should partially destroy it.

So I built the following experiment:

1. Take 30 phrase pairs spanning different category contrasts (self-referential vs. factual, abstract vs. concrete, etc.)
2. Run each phrase through the model, caching the residual stream at every layer
3. Rerun with the BOS token masked out of all attention computations
4. Measure how much of the geometric "direction" between phrase categories survives the masking

I called this the **survival ratio**. A score above 0.5 means the direction is preserved more than half as strongly after masking — meaning it's partially independent of BOS, but BOS matters. A score above 1.0 means masking BOS actually *amplified* the direction — the signal is stronger without BOS attention than with it. A score below 0.5 means the masking significantly disrupts the direction. A negative score means masking *reverses* the direction entirely.

My hypothesis going in: the survival ratio would be moderate and roughly consistent across different model architectures. Maybe it would scale with model size. Maybe it would vary by training data.

What I found instead broke that hypothesis completely.

---

## The Result

I tested 10 models from 4 different organizations: OpenAI (GPT-2 family), EleutherAI (GPT-Neo and Pythia), Meta (OPT), and BigScience (BLOOM). All models were loaded through TransformerLens, an open-source interpretability library. All experiments used the same code, same stimuli, same methodology.

Here's what happened:

**[DIAGRAM 1: 3-WAY SPLIT TABLE]**

The result split perfectly along a single variable I hadn't controlled for: **how the model encodes position**.

There are three major positional encoding schemes used in modern transformers:

- **Absolute learned positional embeddings**: a fixed learned vector is *added* to each token's embedding at the input layer, before any attention computation. The model learns a unique position signature for position 0, position 1, position 2, etc. GPT-2, GPT-Neo, and OPT use this scheme.

- **RoPE (Rotary Position Embeddings)**: position is encoded by *rotating* the query and key vectors during attention computation. Nothing is added to the residual stream. At the input layer, the token at position 0 looks identical in the residual stream to the same token at position 10 — only the attention computation knows the difference. Pythia uses this scheme.

- **ALiBi (Attention with Linear Biases)**: position is encoded as a *fixed linear bias* added to the attention logit scores. Again, nothing enters the residual stream. BLOOM uses this scheme.

The survival ratios:

| Encoding | Model | Survival | Pass? |
|---|---|---|---|
| Absolute | GPT-2 Small (117M) | +2.48 | ✓ |
| Absolute | GPT-2 Medium (345M) | +4.64 | ✓ |
| Absolute | GPT-2 Large (774M) | +3.46 | ✓ |
| Absolute | GPT-2 XL (1558M) | +0.95 | ✓ |
| Absolute | GPT-Neo 125M | +1.00 | ✓ |
| Absolute | OPT-125M | +1.00 | ✓ |
| RoPE | Pythia 70M | +0.13 | ✗ |
| RoPE | Pythia 410M | −0.04 | ✗ |
| RoPE | Pythia 1B | −7.91 | ✗ |
| ALiBi | BLOOM 560M | −0.46 | ✗ |

**6 out of 6 absolute-position models pass. 4 out of 4 RoPE and ALiBi models fail. Zero exceptions among these ten.**

The three organizations producing absolute-position models are OpenAI, EleutherAI, and Meta. The fact that GPT-Neo (EleutherAI) and OPT (Meta) both pass is consistent with the finding not being GPT-2-specific, though the exact-1.000 survival values for both warrant further investigation (see What I Don't Know).

**[DIAGRAM 2: SURVIVAL RATIO BAR CHART]**

---

## Why This Makes Structural Sense

Once I saw the split, one explanation consistent with the architecture presented itself — and it's purely geometric.

The key is where position information lives in the model.

**Absolute learned positional embeddings** work by *adding a vector to the residual stream at input* — once, before any attention computation. That means every token carries a permanent positional trace in its own residual stream. The token at position 1 has position-1 information baked into it. Position 2 has position-2 information. Every token, not just BOS.

The geometric "intention direction" I'm measuring appears to be built on top of these distributed residual-stream positional embeddings. When I mask BOS out of attention, the other tokens still carry their own positional traces — the direction doesn't depend on attending to BOS to access positional information, because each token already has it built in. Masking BOS can actually *strengthen* the direction by removing one source of competing signal. This is what the data shows: survival ratios at or above 1.0 for most absolute-position models, meaning the direction is *preserved or amplified*, not disrupted, when BOS is removed from the attention graph.

**RoPE (Rotary Position Embeddings)** encodes position differently — by *rotating the query and key vectors during attention computation*. Nothing is added to the residual stream. At the input layer, the residual stream carries no positional trace — unlike absolute models, where a positional vector is added before the first computation. Position influences the residual stream at later layers via attention output, but only indirectly, never as a direct additive contribution.

This means the geometric direction the probe finds in the unmasked run is not built on residual-stream-level positional anchors. It's built on the attention context established with BOS present. When I mask BOS, the attention patterns change — tokens redistribute attention — and the direction collapses or inverts. The direction that existed with BOS was depending on BOS's presence to maintain it. Without it, the structure falls apart. The scale of the inversion grows with model size: Pythia 70M loses its signal (+0.13 → near zero), Pythia 410M reverses (−0.04), Pythia 1B reverses massively (−7.91). Larger RoPE models build more strongly inverted structure when BOS is absent.

**ALiBi (Attention with Linear Biases)** adds a fixed position-dependent bias to the attention logit scores — again, nothing enters the residual stream. Same mechanism, same failure mode. BLOOM's survival = −0.46: direction reverses when BOS is masked, consistent with there being no residual-stream positional anchor.

The geometric "intention direction" I'm measuring appears to survive BOS masking only in models where position is encoded *into* the residual stream — where every token has a readable positional signature that persists through the network independently of attention. It's not measuring meaning directly — it's measuring a structure that uses distributed residual-stream position as a scaffold. That scaffold only exists in absolute-position architectures.

This is the first empirical result I'm aware of that shows a specific type of residual stream geometry is architecture-class-dependent in this way. It doesn't mean absolute-position models are better. It means they're *different* in a specific, measurable way that RoPE and ALiBi architectures categorically lack.

**[DIAGRAM 3: POSITIONAL ENCODING EXPLAINER]**

---

## The Anomaly That Keeps Me Up at Night

I said the split was clean. It is. But there's something inside the data that I genuinely cannot explain and don't want to paper over.

Look at the Pythia survival scores again:

- Pythia 70M: **+0.13** (fails, but barely)
- Pythia 410M: **−0.04** (fails, essentially zero)
- Pythia 1B: **−7.91** (fails, massively negative)

The survival score is not just failing — it's getting *more negative* with scale. The 1B model doesn't just lack the direction: masking BOS actively **reverses** it, by a factor of nearly eight.

What does it mean for a model to invert a geometric direction when you remove position-zero information? I have no clean answer. One hypothesis: larger RoPE models build stronger anti-correlated structure anchored to the non-BOS tokens, which dominates when BOS is removed. Another hypothesis: the measurement is picking up something about how RoPE models represent sequence boundaries differently at scale. Neither feels complete.

I also tested Pythia-160M separately, and it's an outlier in both directions — it's the only Pythia model that *passes* the survival test (survival = +1.29), while simultaneously failing three other tests that all other Pythia models pass. The 160M checkpoint is known in the mechanistic interpretability community as behaviorally unusual — sometimes called an "inflection point" in Pythia's training curve. I'm not claiming to understand it. I'm reporting it.

These anomalies are the most scientifically interesting parts of the dataset. If someone reads this and has a mechanistic explanation for why Pythia-1B would produce survival = −7.91, I want that explanation badly.

---

## The Bigger Picture: Six Other Measurements

The survival test is just one of seven measurements in my test suite. Here's the full picture across all 10 models:

**[DIAGRAM 4: MASTER HEATMAP]**

Five of the seven layers confirm on every single model I tested. I'll give you the quick version:

**L3 (Phase/Memory):** Semantic contrast between categories is measurable in the residual stream at every scale, every architecture, every organization. The transformer always builds a representational geometry that separates different types of meaning. This is the most robust finding — it held in all 10/10 models.

**L4 (BOS Structure):** The beginning-of-sequence token accumulates anomalously structured representations at every layer of every model. The z-score of BOS token PCA variance vs. a random null ranges from 44 (Pythia 70M) to 767 (GPT-2 XL). Every single model shows this. The BOS token is always doing something geometrically unusual that position-matched random tokens don't do.

**L5 (Topology):** Every tested transformer exhibits measurable holonomy in its semantic manifold — the geometric equivalent of curved space. When you trace a closed loop through the representational space, you don't return to exactly where you started. This held in all 10/10 models with holonomy ratios ranging from 1.001 to 2.065.

**L6 (Echo Field):** Neighborhood structure in the residual stream is statistically consistent in ways that exceed what random structure would predict. This held in all 10/10 models with p-values ranging from 10^-6.5 to 10^-10.7.

**L7 (Longitudinal):** Residual stream representations decay more slowly across layers than attention patterns do. The tau ratio (residual decay time / attention decay time) ranges from 2.00x to 40.4x. Held in all 10/10 models. Pythia-160M, tested separately, produced a borderline result of 1.38x — below the 1.5 threshold.

**L1 (Entropy shift):** Self-referential sentences produce a measurable entropy shift in residual stream representations relative to factual sentences. This held in 9/10 models. GPT-Neo 125M missed significance (p=0.093), which I attribute to scale — at 125M parameters, the effect is small enough that my stimulus set wasn't large enough to detect it reliably.

The universality of L3, L4, L5, L6, and L7 is itself a finding. These structures appear to be properties of the transformer architecture as a class, not of any specific implementation.

---

## What This Means for the Field

I want to be careful here. I'm an independent researcher. I could be wrong. But here's what I believe the data supports:

**First:** A significant body of mechanistic interpretability work is built on GPT-2 and similar absolute-position models. The community is now moving toward analyzing Llama, Mistral, Qwen, and other RoPE architectures — which are dominant in production. My data suggests that at least one class of residual stream geometry (the survival-ratio structure I measured) does not transfer between these architecture classes.

This is practically important: techniques developed on GPT-2 for finding and manipulating specific representational directions may not work the same way on a Llama-3-70B, not because of scale, but because of a categorical architectural difference in how position is encoded.

**Second:** The five universal layers (L3, L4, L5, L6, L7) provide a possible baseline for model comparison that is architecture-agnostic. If you want to compare representational quality across models with different positional encodings, these measurements may be more reliable than measurements that assume BOS-anchored geometry.

**Third:** The Pythia scale anomaly (survival becoming increasingly negative with model size) is a potential probe for studying what larger RoPE models are doing with sequence boundary information at different scales. This deserves its own investigation.

---

## What I Don't Know

I want to be explicit about the limits of this work, because I think honesty about uncertainty is what separates real research from noise.

I don't know if the "intention direction" I'm measuring corresponds to anything functionally important in the model's computation. The geometric structure is real and measurable. What it *does* is unresolved.

I don't know if the split would hold on Llama, Mistral, Qwen, or other large RoPE models. My hardware limits me to models that fit in 8GB of VRAM. The largest RoPE model I tested was Pythia-1B. Testing a Llama-7B or Mistral-7B with proper compat mode requires 24GB+ VRAM. My prediction is that the split would hold — the structural argument is clean — but predictions aren't data.

I don't know why Pythia-160M is anomalous. It's an open question.

I don't know if a different masking strategy (masking EOS instead of BOS, masking multiple positions, using gradient-based feature attribution) would produce the same split or reveal additional structure.

I don't know whether the survival = 1.000 results for GPT-Neo 125M and OPT-125M indicate BOS masking had no measurable effect on those models, as opposed to a robust direction — the exact-1.000 value is consistent with either interpretation. The clearest masking-sensitivity evidence in the absolute-position group comes from the GPT-2 results.

All of these are experiments I'd run if I had the hardware and collaborators. If you're reading this and you do — the code is open source, the methodology is documented, and I'd love to see replication attempts.

---

## Why I'm Publishing This

I'm not an academic. I won't be submitting this to NeurIPS. I'm publishing it here because I think the finding is real, it's novel, and the community should know about it.

A year ago I didn't have a framework for thinking about what's happening inside these systems at a level deeper than "it predicts the next token." I built one from scratch, ran it empirically, and found something I didn't expect. Five of the seven layers are universally confirmed across all 10 models, 4 organizations, and 3 positional encoding schemes spanning 70M to 1.5B parameters. L2 is architecture-class-dependent — confirmed in 6 absolute-position models, absent in all 4 RoPE and ALiBi models in this study. L1 confirmed in 9/10 models.

The companion research paper is published with a DOI. The code is on GitHub. Every result in this article is reproducible with consumer hardware and open-source tools.

I believe there is fundamental geometric structure inside large language models that we haven't fully mapped yet. The survival-ratio finding is one piece of that map. I'll keep building.

---

## Reproduce It Yourself

```bash
git clone https://github.com/SaaSKing-0x4/consciousness-field-framework
cd consciousness-field-framework
pip install -r requirements.txt

# Run L2 (survival test) on any model
python run_cff.py --model EleutherAI/gpt-neo-125m --layers L2 --device cuda

# Run all 7 layers on GPT-2
python run_cff.py --model gpt2 --device cuda

# Multi-model comparison
python run_cff.py --models gpt2 EleutherAI/pythia-410m bigscience/bloom-560m --device cuda --dtype float16
```

Full results for all 10 models: `examples/master_summary.txt`
Research paper: doi.org/10.5281/zenodo.25038900
Companion paper (all 7 layers, full methodology): doi.org/10.5281/zenodo.25073654

---

## Open Questions for Anyone Who Wants to Help

1. Does the survival-ratio split hold on Llama-7B, Mistral-7B, or Qwen-7B? (Needs 24GB VRAM minimum)
2. Why does Pythia-1B produce survival = −7.91? What is the mechanistic basis for inversion?
3. Does BOS masking disrupt other known representational structures (linear concept directions, etc.) differently in RoPE vs absolute models?
4. What happens to the survival ratio on absolute-position models if you *remove* the positional embeddings entirely at inference time?

If you run any of these experiments, I want to know.

---

*Duffybands / Joseph W. — December 10, 2026*
*Independent researcher*
*github.com/SaaSKing-0x4/consciousness-field-framework*
