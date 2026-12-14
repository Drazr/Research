"""Frozen Stage 1 constants and deterministic plan records."""

from hashlib import sha256
import json
from pathlib import Path

from src.stage2.schema import check

ROOT = Path(__file__).resolve().parents[2]
PINS = json.loads(Path(__file__).with_name("references.json").read_text(encoding="utf-8"))
MODELS = ("qwen", "gemma", "aya")
LANGUAGES = ("en", "hi", "bn", "te")
AYA = {"checkpoint_id": "CohereLabs/aya-vision-8b",
       "revision": "d7601ac8fd3baf6f59c5fc9514c618ef0f24268f", "midpoint": 16}
NAMESPACES = {
    "a": ("probes", "plans", "checkpoints", "predictions", "results"),
    "b": ("probes", "plans", "features", "outputs", "results"),
}
FOLD_SEED = "P5-FIT-20261126-v1"
CUE_SEED = "P5-E38-FIT-20261126-v1"
GATES = {
    "interval": .95, "draws_min": 1900, "draws": 2000, "class_min": 20, "models": ["qwen", "gemma"],
    "dir1": {"nll_gain": .01, "target_nll_equivalence": .01, "correctness_auc_gain": .015,
             "pooled_distinct_image_min_per_outcome": 20, "primary": "image_caption/midpoint/caption_mean"},
    "dir2": {"e02_auroc": .015, "e23_score_shift": .02, "e33_rescue_asymmetry": .015,
             "e33_rank": 3, "e33_c_grid": [.01, .1, 1., 10.]},
    "dir4": {"ranks": [1, 4, 8, 16], "recovery_fraction": .5, "addback_loss": .015,
             "addback_excess": .015, "last_head_equivalence": .005,
             "imitation_vs_procrustes": .015, "ridge_noninferiority": .005},
    "dir5": {"lambda_grid": [0., .01, .1, 1.], "turnover_reduction": .02, "noninferiority": .01,
             "concordance_excess": .02, "minimum_flips_and_nonflips": 10, "threshold": .5,
             "b_pairs": "held_out_with_each_training_source", "draw": 0, "within_context_available": False},
}


def seed_order(seed, value):
    return sha256(f"{seed}|{value}".encode("utf-8")).hexdigest(), value


def fit_folds(ids):
    """Assign balanced folds by hashed image ID. All views inherit their image's fold."""
    check(len(ids) == len(set(ids)) and len(ids) >= 5, "Invalid FIT image inventory")
    return {image: i % 5 for i, image in enumerate(sorted(ids, key=lambda image: seed_order(FOLD_SEED, image)))}


def balanced_cells(targets, ids, category_indices, seed):
    """Select up to 24 distinct FIT/SCREEN images per known class, per root."""
    result = []
    for category, index in category_indices.items():
        strata = {
            str(y): sorted((i for i in ids if targets[i]["values"][index] == y),
                           key=lambda i: seed_order(f"{seed}|{category}|{y}", i))[:24]
            for y in (0, 1)
        }
        result.append({"category": category, "members": strata,
                       "ready": min(map(len, strata.values())) >= 20})
    return result
