"""
Experiment manifest (experiments/report.yaml): which models, evaluations and
tables make up the report, where their outputs live, and how to run them.

Output layout (below RESULTS_ROOT/report/):
    train/<model>/                       training runs (scripts/reproduce/train.py)
    eval/<model>/<target><suffix>/       model evaluations
    eval/baseline/<target><suffix>/      PCM-only (equilibrium) evaluations
where <suffix> encodes non-default conditions, e.g. "_gamma0.05", "_dt5e-05".
Optional manifest defaults (absent in report.yaml, so the report layout is unchanged):
    output_root      replaces "report" in the paths above (keeps other experiment sets apart)
    pcm_kT_scaling   multiply the PCM output (beta F_exc) by kT in the solver (correct physics, 2026-11-23)
    md_velocity      "current" (report) or "velocity" (v = J/n) for the metrics in tables.py
"""
import glob
import json
import os
import sys
from dataclasses import dataclass, field

import yaml

from neural_ddft.utils import paths

DEFAULT_MANIFEST = os.path.join(paths.DDFT_ROOT, "experiments", "report.yaml")
SHIPPED_MODELS = os.path.join(paths.DDFT_ROOT, "models", "report")


def output_root(defaults):
    return os.path.join(paths.RESULTS_ROOT, defaults.get("output_root", "report"))


def load(manifest=None):
    with open(manifest or DEFAULT_MANIFEST) as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Evaluation:
    """One evaluation run: a model (or the PCM-only baseline if model is None) on a target."""
    model: str | None
    target: str
    gamma: float
    dt: float
    t_range: float
    diffusion_coeff: float | None = None
    pcm_kT_scaling: bool | None = None   # None: manifest default; False/True overrides it (figures only)

    @property
    def is_baseline(self):
        return self.model is None

    def suffix(self, defaults):
        s = ""
        if self.gamma != defaults["gamma"]:
            s += f"_gamma{self.gamma:g}"
        if self.dt != defaults["dt"]:
            s += f"_dt{self.dt:g}"
        if self.t_range != defaults["t_range"]:
            s += f"_t{self.t_range:g}"
        if self.diffusion_coeff is not None:
            s += f"_diff{self.diffusion_coeff:g}"
        if self.pcm_kT_scaling is not None and self.pcm_kT_scaling != bool(defaults.get("pcm_kT_scaling")):
            s += "_kT" if self.pcm_kT_scaling else "_nokT"
        return s

    def out_dir(self, defaults):
        who = "baseline" if self.is_baseline else self.model
        return os.path.join(output_root(defaults), "eval", who, self.target + self.suffix(defaults))

    def name(self, defaults):
        return f"{'baseline' if self.is_baseline else self.model} -> {self.target}{self.suffix(defaults)}"


@dataclass
class Row:
    label: str
    models: list
    target: str
    evaluations: list = field(default_factory=list)   # one per model (seed)
    baseline: Evaluation = None


def table_rows(manifest, table):
    d = manifest["defaults"]
    rows = []
    for r in manifest["tables"][table]["rows"]:
        models = r.get("models") or [r["model"]]
        gamma, dt, t_range = r.get("gamma", d["gamma"]), r.get("dt", d["dt"]), r.get("t_range", d["t_range"])
        row = Row(label=r.get("label", f"{models[0]} -> {r['target']}"), models=models, target=r["target"])
        row.evaluations = [Evaluation(m, r["target"], gamma, dt, t_range) for m in models]
        # the baseline always runs the full time; shorter model runs are compared time-matched
        row.baseline = Evaluation(None, r["target"], gamma, d["dt"], d["t_range"])
        rows.append(row)
    return rows


def extra_evaluations(manifest):
    """Evaluations needed only for figures (listed under `figures_extra` in the manifest)."""
    d = manifest["defaults"]
    out = []
    for e in manifest.get("figures_extra", []):
        out.append(Evaluation(e.get("model"), e["target"], e.get("gamma", d["gamma"]), e.get("dt", d["dt"]),
                              e.get("t_range", d["t_range"]), e.get("diffusion_coeff"), e.get("pcm_kT_scaling")))
    return out


def all_evaluations(manifest, tables=None):
    """Unique evaluations (models and baselines) of the given tables (default: all) plus figure extras."""
    seen = {}
    for t in tables or manifest["tables"]:
        for row in table_rows(manifest, t):
            for e in row.evaluations + [row.baseline]:
                seen.setdefault(e, None)
    if tables is None:
        for e in extra_evaluations(manifest):
            seen.setdefault(e, None)
    return list(seen)


def model_config(manifest, model):
    return os.path.join(paths.DDFT_ROOT, manifest["models"][model]["config"])


def model_mode(manifest, model):
    with open(model_config(manifest, model)) as f:
        return yaml.safe_load(f).get("model_mode", "hybrid")


def trained_checkpoint(model, defaults=None):
    """Final checkpoint of a finished training run, or None (also while the run is still training).

    Accepts checkpoints/final.ckpt (label-supervised runs) or the checkpoint of the last curriculum epoch
    (hybrid_epoch_<sum of the curriculum epochs>.ckpt, from the run's config.json). Before 2026-11-23 the newest
    checkpoint was returned, so an evaluation started during training silently used an intermediate epoch.
    """
    run = os.path.join(output_root(defaults or {}), "train", model)
    for name in ("final.ckpt", "final.pt"):   # final.pt: Zimmermann nets (train_zimmermann_labels.py), written only at the end
        final = os.path.join(run, "checkpoints", name)
        if os.path.exists(final):
            return final
    try:
        with open(os.path.join(run, "config.json")) as f:
            n_epochs = sum(int(ph["epochs"]) for ph in json.load(f)["curriculum"])
    except (OSError, KeyError, ValueError, TypeError):
        return None
    last = glob.glob(os.path.join(run, "checkpoints", f"*_epoch_{n_epochs:03d}.ckpt"))
    return last[0] if last else None


def shipped_dir(defaults=None):
    """Folder of the shipped checkpoints: manifest default `shipped_models` (relative to DDFT_ROOT) or models/report."""
    rel = (defaults or {}).get("shipped_models")
    return os.path.join(paths.DDFT_ROOT, rel) if rel else SHIPPED_MODELS


def checkpoint(model, source="shipped", defaults=None):
    if source == "trained":
        ckpt = trained_checkpoint(model, defaults)
        if ckpt is None:
            raise FileNotFoundError(f"no trained checkpoint for '{model}'; run scripts/reproduce/train.py first")
        return ckpt
    base = os.path.join(shipped_dir(defaults), model)
    return base + ".pt" if os.path.exists(base + ".pt") else base + ".ckpt"   # .pt: Zimmermann nets


def eval_command(manifest, e, source="shipped", max_wall_clock=4 * 3600):
    """Command line of scripts/evaluation/phiflow_eval.py for one evaluation (run in DDFT_ROOT)."""
    d = manifest["defaults"]
    cmd = [sys.executable, "scripts/evaluation/phiflow_eval.py"]
    if e.is_baseline:
        cmd += ["--model_mode", "equilibrium"]
    else:
        mode = model_mode(manifest, e.model)
        ckpt_flag = {"hybrid_power": "--power_model_path", "zimmermann": "--zimmermann_model_path",
                     "zimmermann_full": "--zimmermann_model_path"}.get(mode, "--sup_model_path")
        cmd += ["--config", model_config(manifest, e.model), "--model_mode", mode,
                ckpt_flag, checkpoint(e.model, source, d)]
    cmd += ["--base_model_path", d["base_model_path"],
            "--md_path", paths.md_dir(e.target, e.gamma),
            "--gamma", str(e.gamma), "--eta", str(d["eta"]), "--dt", str(e.dt), "--t_range", str(e.t_range),
            "--max_wall_clock_seconds", str(max_wall_clock),
            "--run_id", e.name(d).replace(" -> ", "_on_").replace("/", "_"),
            "--out_dir", e.out_dir(d)]
    if e.diffusion_coeff is not None:
        cmd += ["--diffusion_coeff", str(e.diffusion_coeff)]
    if e.pcm_kT_scaling if e.pcm_kT_scaling is not None else d.get("pcm_kT_scaling"):
        cmd += ["--pcm_kT_scaling"]
    return cmd


TRAINERS = {   # manifest models[...]["trainer"] -> training script (run in DDFT_ROOT)
    "phiflow": "scripts/training/train_phiflow.py",                  # end-to-end through the solver (default)
    "labels": "scripts/labels/train_label_supervised.py",            # regression on force labels (sampled or inverted)
    "zimmermann": "scripts/labels/train_zimmermann_labels.py",       # full internal force net, no PCM
}


def _label_args(args):
    """Optional arguments of the label scripts from a manifest `args` mapping (lists -> repeated values)."""
    cmd = []
    for k, v in args.items():
        if isinstance(v, dict):
            v = json.dumps(v)
        cmd += [f"--{k}"] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])
    return cmd


def train_command(manifest, model):
    """Command line of the training script of one model (run in DDFT_ROOT).

    trainer phiflow (default): train_phiflow.py with the model's config (and seed).
    trainer labels / zimmermann: the label scripts; `md` lists dataset names (resolved with paths.md_dir), the
    other `args` are passed on as --key value; eta and gamma come from the manifest defaults.
    """
    spec = manifest["models"][model]
    d = manifest["defaults"]
    out = os.path.join(output_root(d), "train", model)
    trainer = spec.get("trainer", "phiflow")
    if trainer == "phiflow":
        cmd = [sys.executable, TRAINERS[trainer], "--config", model_config(manifest, model), "--out_dir", out]
        if d.get("pcm_kT_scaling"):
            cmd += ["--pcm_kT_scaling"]
        if "seed" in spec:
            cmd += ["--seed", str(spec["seed"])]
        return cmd
    if trainer not in TRAINERS:
        raise ValueError(f"unknown trainer {trainer!r} for model {model}")
    args = dict(spec.get("args", {}))
    md = [paths.md_dir(t, d["gamma"]) for t in args.pop("md")]
    cmd = [sys.executable, TRAINERS[trainer], "--md", *md, "--out", out]
    if trainer == "labels":
        if not d.get("pcm_kT_scaling"):
            raise ValueError("the label scripts use the kT-scaled PCM force; set pcm_kT_scaling in the manifest")
        cmd += ["--eta", str(d["eta"]), "--gamma", str(d["gamma"])]
    if "seed" in spec:
        args["seed"] = spec["seed"]
    return cmd + _label_args(args)


def label_file(manifest, name):
    """Path of an exported label file (manifest `label_files`), as written in the configs (relative to DDFT_ROOT)."""
    return os.path.relpath(os.path.join(output_root(manifest["defaults"]), "labels", name + ".npz"), paths.DDFT_ROOT)


def label_file_commands(manifest):
    """(path, command) for every label file of the manifest that does not exist yet (needed by mixed-loss models)."""
    d = manifest["defaults"]
    out = []
    for name, spec in manifest.get("label_files", {}).items():
        path = label_file(manifest, name)
        if os.path.exists(os.path.join(paths.DDFT_ROOT, path)):
            continue
        md = [paths.md_dir(t, d["gamma"]) for t in spec["md"]]
        out.append((path, [sys.executable, TRAINERS["labels"], "--md", *md, "--out", os.path.dirname(path),
                           "--labels", spec["labels"], "--eta", str(d["eta"]), "--gamma", str(d["gamma"]),
                           "--export_labels", path]))
    return out


def is_done(e, manifest):
    return os.path.exists(os.path.join(e.out_dir(manifest["defaults"]), "summary.json"))


def n_saved(out_dir):
    """Number of saved density frames of an evaluation folder."""
    return len(glob.glob(os.path.join(out_dir, "rho*.npy")))


def stop_reason(out_dir):
    """None if the evaluation reached its end time, else "diverged" or "time limit" (from summary.json)."""
    import json
    with open(os.path.join(out_dir, "summary.json")) as f:
        blowup = json.load(f).get("blowup") or {}
    if not blowup.get("occurred"):
        return None
    return "time limit" if "wall-clock" in (blowup.get("reason") or "") else "diverged"
