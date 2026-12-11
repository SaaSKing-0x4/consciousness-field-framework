"""
run_cff.py — Consciousness Field Framework test runner

Usage:
  python run_cff.py --model gpt2
  python run_cff.py --models gpt2 gpt2-medium EleutherAI/pythia-410m
  python run_cff.py --model gpt2 --layers L1 L3 L7
  python run_cff.py --model gpt2 --output results/gpt2.txt

Supports any model in the TransformerLens model zoo. All 7 layers use
standardized hook names (blocks.{layer}.hook_resid_post, etc.) that work
identically across GPT-2, Pythia, GPT-J, OPT, Llama, Mistral, and all
other TransformerLens-supported architectures.
"""

import sys
import argparse
import time
import warnings
import torch
import numpy as np

warnings.filterwarnings("ignore")


def load_model(model_name, device):
    try:
        from cff.bridge import TransformerBridge
        model = TransformerBridge.boot_transformers(model_name, device=device)
        model.enable_compatibility_mode()
    except ImportError:
        import transformer_lens
        model = transformer_lens.HookedTransformer.from_pretrained(model_name)
        model = model.to(device)
    model.eval()
    return model


def run_model(model_name, device, layers_to_run, label=None):
    if label is None:
        label = model_name

    print(f"\n{'='*60}")
    print(f"Loading {model_name}...")
    t0 = time.time()
    model = load_model(model_name, device)
    dt = time.time() - t0
    print(f"  d_model={model.cfg.d_model}, n_layers={model.cfg.n_layers}  [{dt:.1f}s]")

    from cff import LAYER_TESTS
    results = {}
    for layer_id, layer_name, test_fn, metric_name in LAYER_TESTS:
        if layers_to_run and layer_id not in layers_to_run:
            continue
        result = test_fn(model, device, label=label)
        results[layer_id] = result

    return results


def print_summary(all_results):
    models = list(all_results.keys())
    if not models:
        return

    # Header
    print(f"\n{'='*72}")
    print(f"{'Layer':<26} {'Metric':<20} " + "  ".join(f"{m[:14]:<14}" for m in models))
    print(f"{'-'*26} {'-'*20} " + "  ".join(["-"*14]*len(models)))

    from cff import LAYER_TESTS
    for layer_id, layer_name, _, metric_name in LAYER_TESTS:
        label = f"{layer_id} {layer_name}"
        row = f"{label:<26} {metric_name:<20} "
        vals = []
        for m in models:
            r = all_results[m].get(layer_id, {})
            if not r:
                vals.append(f"{'SKIP':<14}")
                continue
            v = r.get("value", 0.0)
            ok = r.get("confirmed", False)
            cell = f"{v:+.3f} [{'OK' if ok else '--'}]"
            vals.append(f"{cell:<14}")
        print(row + "  ".join(vals))

    # Confirmation totals
    print(f"{'-'*26} {'-'*20} " + "  ".join(["-"*14]*len(models)))
    for m in models:
        total = len(all_results[m])
        confirmed = sum(1 for r in all_results[m].values() if r.get("confirmed", False))
        print(f"  {m}: {confirmed}/{total} confirmed")


def main():
    parser = argparse.ArgumentParser(description="Consciousness Field Framework test runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str, help="Single model to test")
    group.add_argument("--models", nargs="+", type=str, help="Multiple models for scale comparison")
    parser.add_argument("--layers", nargs="+", default=None,
                        choices=["L1","L2","L3","L4","L5","L6","L7"],
                        help="Subset of layers to test (default: all 7)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda / cpu (default: auto-detect)")
    parser.add_argument("--output", type=str, default=None,
                        help="Write results table to this file")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    models = [args.model] if args.model else args.models
    layers_to_run = set(args.layers) if args.layers else None

    all_results = {}
    for model_name in models:
        try:
            results = run_model(model_name, device, layers_to_run)
            all_results[model_name] = results
        except Exception as e:
            print(f"\n[ERROR] {model_name}: {e}")
            import traceback; traceback.print_exc()

    if all_results:
        print_summary(all_results)

    if args.output and all_results:
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        print_summary(all_results)
        output = sys.stdout.getvalue()
        sys.stdout = old_stdout
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
