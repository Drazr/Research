
"""Track A2 matched-image scoring and frozen probe replay."""
from functools import lru_cache
import hashlib

import numpy as np
from scipy.special import expit
from sklearn.utils.extmath import randomized_svd

from src.stage2.schema import check, plain
from src.stage3.data import _read_verified_group
from src.stage3.engine import transform
from src.stage4.metrics import bootstrap_counts, bootstrap_interval
from src.stage4.plan import load_bootstrap
from src.stage4.predictions import _selected_parameters, load_prediction_block

from .contracts import GATES, LANGUAGES
from .stage2 import load_plan


def average(items):
    return np.mean(items, axis=0)


def random_orthogonal_bases(dim, rank, *, seed_key, n_controls=8):
    digest = hashlib.sha256(f"P5-A2-controls-v1|{seed_key}|{rank}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return [np.linalg.qr(rng.standard_normal((dim, rank)), mode="reduced")[0] for _ in range(n_controls)]


def project(x, basis):
    return (x @ basis) @ basis.T


def auc_draws(y, score, known, counts):
    """Weighted tie-aware AUC for the point and all paired draws."""
    order = np.argsort(score[known], kind="stable")
    yy = np.asarray(y[known][order], dtype=bool)
    if not len(yy) or not yy.any() or yy.all():
        return np.full(len(counts), np.nan)
    counts = counts[:, known][:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(score[known][order]) != 0) + 1]
    positive = np.add.reduceat(counts * yy, starts, axis=1)
    negative = np.add.reduceat(counts * (~yy), starts, axis=1)
    pairs = positive.sum(1) * negative.sum(1)
    wins = (positive * (negative.cumsum(1) - 0.5 * negative)).sum(1)
    return np.divide(wins, pairs, out=np.full(len(counts), np.nan), where=pairs > 0)


def interval(values):
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                **bootstrap_interval(values[1:]))


def contrast(values, margin, *, lower=0.0):
    out = interval(values)
    eligible = out["estimate"] is not None and out["valid_draws"] >= GATES["draws_min"]
    passed = eligible and out["estimate"] >= margin and out["lower"] > lower
    ruled_out = eligible and (out["upper"] < margin or out["upper"] <= lower)
    out.update(margin=margin, lower_bound=lower,
               decision="advance" if passed else "park" if ruled_out else "inconclusive")
    return out


def combined(branch):
    decisions = [record["decision"] for record in branch]
    if all(x == "advance" for x in decisions):
        return "advance"
    return "park" if "park" in decisions else "inconclusive"


class CpuLane:
    def __init__(self, root, ref, worker, model):
        self.store, self.ref, self.plan, self.binding = load_plan(root, "a", ref, binding=True)
        self.lane = self.plan["lanes"][model][worker]
        self.model, self.worker = model, worker
        self.common = self.plan["common"]
        self.stage4 = self.binding.stage4_plan
        self.fit = self.stage4.fit
        self.primary = [self.stage4["categories"].index(c) for c in self.common["categories"]]
        self.depth = self.common["midpoints"][model]
        self.groups = {(g["condition"], g["site"], g["language"]): i
                       for i, g in self.fit["groups"].items() if g["source"] == "vlm" and g["model"] == model}
        self.inputs = []
        self.parity = {}
        draws = load_bootstrap(self.stage4)
        self.counts = np.vstack([np.ones(draws.shape[1], dtype=np.int64), bootstrap_counts(draws, draws.shape[1])])
        if self.lane["status"] != "fit_only":
            self.y, self.known = self.labels("SCREEN")

    def gid(self, condition, depth, pool, language):
        return self.groups[condition, f"decoder:{depth}:{pool}", language]

    def labels(self, split):
        values = np.asarray([self.fit["targets"][i]["values"] for i in self.common["ids"][split]], dtype=object)
        known = values != None
        return np.where(known, values, 0).astype(np.int8), known

    @lru_cache(maxsize=16)
    def matrix(self, gid, split):
        check(split in ("FIT", "DEV-S", "DEV-C", "SCREEN"), "Closed numeric split")
        rows, x = _read_verified_group(self.fit, self.stage4.store, gid, split)
        indexes = {row["image_id"]: i for i, row in enumerate(rows)}
        ids = self.common["ids"][split]
        check(len(indexes) == len(rows) == len(ids) and set(indexes) == set(ids), "Unmatched image rows")
        self.inputs.append(plain(self.fit["groups"][gid]["releases"][split]))
        return x[[indexes[i] for i in ids]]

    @lru_cache(maxsize=12)
    def head(self, gid):
        coef, bias, valid, _, stats = _selected_parameters(self.stage4, gid)
        self.inputs.extend([plain(self.stage4["ordinary"][gid]["candidate"]), plain(stats["reference"])])
        return coef, bias, valid, stats

    def score(self, gid, x):
        coef, bias, valid, stats = self.head(gid)
        return np.asarray(transform(x, stats) @ coef.T) + bias, valid

    @lru_cache(maxsize=24)
    def block(self, gid, split="SCREEN"):
        check(split in ("SCREEN", "DEV-C"), "Closed prediction split")
        block_id, = [bid for bid, block in self.stage4["blocks"].items()
                     if block["target_group"] == gid and block["split"] == split]
        ref = plain(self.binding.stage4_release["predictions"][block_id])
        self.inputs.append(ref)
        return load_prediction_block(self.stage4, ref, expected_block=block_id)

    def accepted(self, source, target, split="SCREEN"):
        pred, = [p for p in self.block(target, split).values() if p.route["source_group"] == source]
        indexes = {row["image_id"]: i for i, row in enumerate(pred.rows)}
        ids = self.common["ids"][split]
        check(len(indexes) == len(pred.rows) == len(ids) and set(indexes) == set(ids), "Prediction rows differ")
        return pred.logits[[indexes[i] for i in ids]], pred.estimable

    def match(self, source, target, x):
        expected, valid = self.accepted(source, target)
        actual, fitted = self.score(source, x)
        maximum = float(np.max(np.abs(actual - expected)))
        check(np.array_equal(valid, fitted) and maximum <= 1e-12, "Frozen Stage 4 score parity failed")
        self.parity[f"{source}/{target}"] = maximum

    def macro(self, z, estimable, *, metric="auc", rank_logits=False):
        panels = []
        for k in self.primary:
            y = self.y[:, k]
            known = self.known[:, k] & estimable[k]
            if min(int(y[known].sum()), int((1 - y[known]).sum())) < GATES["class_min"]:
                panels.append(np.full(len(self.counts), np.nan))
            elif metric == "auc":
                score = z[:, k] if rank_logits else expit(z[:, k])
                panels.append(auc_draws(y, score, known, self.counts))
            else:
                p = np.clip(expit(z[:, k]), 1e-15, 1 - 1e-15)
                values = (p >= .5) == y if metric == "acc" else -(y*np.log(p)+(1-y)*np.log1p(-p))
                mass = self.counts[:, known]
                panels.append((mass @ values[known]) / mass.sum(1))
        return average(panels)

    def support(self):
        return {self.stage4["categories"][k]: {"positive": int(self.y[self.known[:, k], k].sum()),
            "negative": int((1-self.y[self.known[:, k], k]).sum())} for k in self.primary}


def residual_basis(residuals, max_rank):
    _, _, vectors = randomized_svd(residuals - residuals.mean(0), n_components=max_rank,
                                   random_state=20261126, n_iter=7)
    return vectors.T
