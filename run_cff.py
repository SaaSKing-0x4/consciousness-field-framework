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

Multi-model runs use --subprocess-per-model (enabled by default when
--models is passed) to spawn a fresh Python process per model so that
the CUDA context fully resets between runs.
"""

import sys
import os
import json
import subprocess
import tempfile
import argparse
import time
import warnings
import torch
import numpy as np

warnings.filterwarnings("ignore")


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_model(model_name, device, dtype=None):
    from transformer_lens import TransformerBridge
    kwargs = {"device": device}
    if dtype is not None:
        kwargs["dtype"] = dtype
    model = TransformerBridge.boot_transformers(model_name, **kwargs)
    try:
        model.enable_compatibility_mode()
    except torch.cuda.OutOfMemoryError:
        print("  [warn] enable_compatibility_mode OOM — running without weight folding")
        torch.cuda.empty_cache()
    model.eval()
    return model


def run_model(model_name, device, layers_to_run, dtype=None, label=None):
    if label is None:
        label = model_name

    print(f"\n{'='*60}")
    print(f"Loading {model_name}...")
    t0 = time.time()
    model = load_model(model_name, device, dtype=dtype)
    dt = time.time() - t0
    print(f"  d_model={model.cfg.d_model}, n_layers={model.cfg.n_layers}  [{dt:.1f}s]")

    from cff import LAYER_TESTS
    results = {}
    for layer_id, layer_name, test_fn, metric_name in LAYER_TESTS:
        if layers_to_run and layer_id not in layers_to_run:
            continue
        result = test_fn(model, device, label=label)
        results[layer_id] = result

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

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
    parser.add_argument("--dtype", type=str, default=None,
                        choices=["float32", "float16", "bfloat16"],
                        help="Model dtype (default: float32). Use float16/bfloat16 for large models on limited VRAM.")
    parser.add_argument("--output", type=str, default=None,
                        help="Write results table to this file")
    parser.add_argument("--json-output", type=str, default=None,
                        help=argparse.SUPPRESS)  # internal: subprocess writes JSON here
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.dtype) if args.dtype else None
    if dtype:
        print(f"dtype: {args.dtype}")

    models = [args.model] if args.model else args.models
    layers_to_run = set(args.layers) if args.layers else None

    # Single model: run in-process (or write JSON for subprocess caller)
    if len(models) == 1:
        try:
            results = run_model(models[0], device, layers_to_run, dtype=dtype)
            if args.json_output:
                with open(args.json_output, "w", encoding="utf-8") as f:
                    json.dump(results, f, cls=_NumpyEncoder)
                return
            all_results = {models[0]: results}
        except Exception as e:
            print(f"\n[ERROR] {models[0]}: {e}")
            import traceback; traceback.print_exc()
            all_results = {}
    else:
        # Multi-model: spawn a fresh subprocess per model so CUDA resets fully
        all_results = {}
        for model_name in models:
            tmpfile = tempfile.mktemp(suffix=".json")
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--model", model_name,
                   "--device", device,
                   "--json-output", tmpfile]
            if args.layers:
                cmd += ["--layers"] + args.layers
            if args.dtype:
                cmd += ["--dtype", args.dtype]
            try:
                subprocess.run(cmd, check=True)
                with open(tmpfile, "r", encoding="utf-8") as f:
                    all_results[model_name] = json.load(f)
            except subprocess.CalledProcessError as e:
                print(f"\n[ERROR] {model_name}: subprocess exited with code {e.returncode}")
            except Exception as e:
                print(f"\n[ERROR] {model_name}: {e}")
            finally:
                if os.path.exists(tmpfile):
                    os.unlink(tmpfile)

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
