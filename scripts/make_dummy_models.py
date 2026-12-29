"""Create (or remove) random-weight checkpoints in models/ for UI/API development.

The checkpoints use the real GPT-2 vocabulary and real architectures, so the
app lists, loads, switches and streams from them exactly as it would with
trained models -- the generated text is just gibberish. They are marked
`"dummy": true` in their metadata so the UI can badge them.

    python scripts/make_dummy_models.py            # create
    python scripts/make_dummy_models.py --force    # recreate, overwriting
    python scripts/make_dummy_models.py --clean    # delete all dummy checkpoints

Pair with DEV_LOAD_DELAY_SECONDS=3 when running the app to make model loads
slow enough to see the loading state.
"""
import argparse
import glob
import os
import sys

# This script lives in scripts/, but imports project modules (checkpoints.py,
# model.py) and writes to models/, both relative to the project root. Put the
# root on the import path and make it the working directory, so the script
# works no matter which directory it is run from.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# Imported after the sys.path change above, hence the noqa markers.
import torch  # noqa: E402

from checkpoints import MODELS_DIR, build_meta, read_meta, sidecar_path, write_sidecar  # noqa: E402
from model import MODEL_PRESETS, GPT3Config, GPT3Model  # noqa: E402

# Must match the GPT-2 tokenizer that app.py uses, so every token id the model
# can generate decodes to real text (a smaller vocab would also work, but
# would not exercise the same code paths as a trained checkpoint).
VOCAB_SIZE = 50257

# The dummy checkpoints to create, as: name -> (architecture, prompt_mode, extra metadata).
#
# They are chosen to cover what the UI needs to display:
#   - both prompt modes: "instruct" (fine-tuned, Alpaca template) and "raw" (base model);
#   - a named preset ("tiny") and a custom size with no preset name;
#   - fine-tuning metadata (final_loss, dataset, ...) vs pretraining metadata
#     (best_val_loss), including a run that was interrupted with Ctrl+C.
# The metadata values are made up but realistic; they are only for display.
DUMMIES = {
    # ~16M params, same architecture train.py uses when training from scratch.
    "dummy-tiny-instruct": (
        dict(MODEL_PRESETS["tiny"]), "instruct",
        dict(dataset="tatsu-lab/alpaca", data_fraction="20%", steps=1200, final_loss=2.41,
             learning_rate=5e-4, base_checkpoint=None, interrupted=False),
    ),
    # Stands in for pretrain.py's output (models/pretrained_weights.pth).
    "dummy-tiny-base": (
        dict(MODEL_PRESETS["tiny"]), "raw",
        dict(steps=5000, best_val_loss=3.87),
    ),
    # ~30M params with a custom (non-preset) shape and a longer context, so
    # switching between models changes the architecture shown in the UI.
    "dummy-small-instruct": (
        dict(block_size=256, n_layer=6, n_head=6, n_embd=384), "instruct",
        dict(dataset="tatsu-lab/alpaca", data_fraction="100%", steps=3400, final_loss=1.96,
             learning_rate=5e-5, base_checkpoint="models/dummy-tiny-base.pth", interrupted=True),
    ),
}


def create(force: bool) -> None:
    """Write every checkpoint in DUMMIES to models/<name>.pth.

    Each is saved in exactly the format train.py produces -- {"model", "config",
    "meta"} plus a <name>.json metadata sidecar -- so the app treats them like
    real checkpoints. Existing files are left alone unless `force` is set.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    for seed, (name, (arch, mode, extra)) in enumerate(DUMMIES.items()):
        path = os.path.join(MODELS_DIR, f"{name}.pth")
        if os.path.exists(path) and not force:
            print(f"skip   {path} (exists; use --force to overwrite)")
            continue

        # A fixed seed per model makes the random weights (and therefore the
        # gibberish they generate) identical every time the script is run.
        torch.manual_seed(seed)
        arch = dict(vocab_size=VOCAB_SIZE, **arch)
        # A freshly constructed model already has randomly initialized
        # weights; no training happens here.
        model = GPT3Model(GPT3Config(**arch))

        # build_meta fills in created_at, preset name and parameter count, like
        # for a real run; "dummy": True is what lets the UI badge these and
        # what clean() uses to find them again.
        meta = build_meta(arch, mode, dummy=True, **extra)
        torch.save({"model": model.state_dict(), "config": arch, "meta": meta}, path)
        write_sidecar(path, meta)
        print(f"wrote  {path} ({meta['param_count'] / 1e6:.1f}M params, {mode})")


def clean() -> None:
    """Delete every checkpoint in models/ whose metadata says `"dummy": true`,
    along with its .json sidecar.

    Files are selected by their metadata, not by name, so a real checkpoint
    that happens to be called "dummy-..." is never deleted.
    """
    for path in glob.glob(os.path.join(MODELS_DIR, "*.pth")):
        try:
            is_dummy = read_meta(path).get("dummy") is True
        except Exception:
            # Unreadable (e.g. still being written by a training run): we
            # can't tell whether it's a dummy, so leave it alone.
            continue
        if is_dummy:
            os.remove(path)
            if os.path.exists(sidecar_path(path)):
                os.remove(sidecar_path(path))
            print(f"removed {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # --force and --clean contradict each other, so argparse rejects both at once.
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--force", action="store_true", help="overwrite existing dummy checkpoints")
    group.add_argument("--clean", action="store_true", help="delete all checkpoints marked dummy")
    args = parser.parse_args()

    if args.clean:
        clean()
    else:
        create(force=args.force)
