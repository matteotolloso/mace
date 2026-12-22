"""CPU diagnostics behind the direction review of 2026-12-23 (papers/strategy/DIRECTION.md).

They read recorded per-split outputs, split files and training logs, train nothing and change no
existing file. They are planning evidence, not paper results: several are proxies or single-split
first looks, and each section says so.

    python -m uq.evaluation.direction_diagnostics            # all sections, a few minutes
    python -m uq.evaluation.direction_diagnostics --only label_gap equal_cost

Output: results/tables/direction_diagnostics.txt (written only when every section runs).
"""
import argparse
import re
import subprocess
from datetime import date
from functools import lru_cache

import numpy as np

from uq import paths, registry
from uq.evaluation import reliability as rel
from uq.evaluation import support_filter as sf

OUT = paths.RESULTS / "tables" / "direction_diagnostics.txt"
DATASETS = ("ani1x-system", "ani1x-energy")
TESTS = ("id", "ood")
SPLITS = range(5)
T95 = 2.776  # two-sided 95% Student t, df = 4
DFT_KEY, CC_KEY = "wb97x_tz.energy", "ccsd(t)_cbs.energy"

# Seconds per label for 14-atom ANI-1ccx molecules, ORCA: Vinod & Zaspel, arXiv:2606.02662v1, Table ST3.
SECONDS_DFT, SECONDS_CC = 40.34815, 157.2737
RATIOS = (2, SECONDS_CC / SECONDS_DFT, 10, 30, 100)
N_CC, N_DFT = 5_000, 50_000

_lines = []


def say(text=""):
    print(text, flush=True)
    _lines.append(text)


def mean_ci(values, fmt="{:.3f}"):
    v = np.asarray(values, float)
    h = T95 * v.std(ddof=1) / len(v) ** 0.5
    return f"{fmt.format(v.mean())} [{fmt.format(v.mean() - h)}, {fmt.format(v.mean() + h)}]"


def geo_ci(values, fmt="{:.2f}"):
    v = np.log(np.asarray(values, float))
    h = T95 * v.std(ddof=1) / len(v) ** 0.5
    center, low, high = (fmt.format(np.exp(x)) for x in (v.mean(), v.mean() - h, v.mean() + h))
    return f"{center} [{low}, {high}]"


@lru_cache(maxsize=None)
def predictions(experiment, test, split, prefix=""):
    """Support-filtered per-configuration absolute error (eV/atom) and AU, EU, TU of one split."""
    path = paths.split_evaluation_dir(experiment, split) / f"{prefix}reliability_{test}_nocal_raw.csv"
    if not path.exists():
        return None
    rows, _ = sf.filter_raw_rows(rel.read_raw_csv(path), experiment, test, split)

    def column(key):
        return np.array([float(row[key]) for row in rows])

    return abs(column("error")), column("aleatoric_var"), column("epistemic_var"), column("total_var")


def ence(variance, squared_error, bins=15):
    order = np.argsort(variance)
    mv = np.array([variance[i].mean() for i in np.array_split(order, bins)])
    mse = np.array([squared_error[i].mean() for i in np.array_split(order, bins)])
    return float(np.mean(abs(mv - mse) / mv))


def accuracy(error):
    return {"RMSE": 1e3 * np.sqrt((error**2).mean()), "MAE": 1e3 * error.mean(), "MedAE": 1e3 * np.median(error)}


# --------------------------------------------------------------------------------------------------
def label_gap():
    """How far apart are the DFT and CC labels once per-element offsets are refitted on cc_train?"""
    from ase.io import iread

    def load(dataset, split, role):
        x, dft, cc = [], [], []
        for atoms in iread(str(registry.dataset(dataset).file("hf", role, split)), ":"):
            z = atoms.get_atomic_numbers()
            x.append([(z == k).sum() for k in (1, 6, 7, 8)])
            dft.append(atoms.info[DFT_KEY])
            cc.append(atoms.info[CC_KEY])
        return np.array(x, float), np.array(dft), np.array(cc)

    for dataset in DATASETS:
        gaps = {}
        for split in SPLITS:
            x, dft, cc = load(dataset, split, "train")
            w = 1 / x.sum(1)
            shift, *_ = np.linalg.lstsq(x * w[:, None], (cc - dft) * w, rcond=None)
            for role in ("val", "id", "ood"):
                x, dft, cc = load(dataset, split, role)
                residual = 1e3 * ((cc - dft) - x @ shift) / x.sum(1)
                gaps.setdefault(role, []).append(np.sqrt((residual**2).mean()))
        for role, values in gaps.items():
            say(f"  {dataset:13s} cc {role:4s} RMS label gap {geo_ci(values)} meV/atom")


def equal_cost():
    """PROXY. LF->HF (50k DFT + 5k CC) against an HF-only model given the same label cost.

    HF-only at N labels is interpolated (log-log per split; linear in log N for AUSE) between HF-only at
    5k CC labels and the 50k-label LF-only ensemble scored on its own DFT labels, i.e. assuming that the
    CC surface is as hard to learn as the DFT one. Costs of validation labels are ignored.
    """
    n_equal = N_CC + N_DFT * SECONDS_DFT / SECONDS_CC
    say(f"  label cost {SECONDS_DFT:.1f} s DFT, {SECONDS_CC:.1f} s CC -> ratio {SECONDS_CC / SECONDS_DFT:.2f}; "
        f"the LF->HF budget buys {n_equal:.0f} CC labels")
    for dataset in DATASETS:
        for test in TESTS:
            get = {name: [predictions(f"{dataset}/mace-mve/{protocol}", test, s) for s in SPLITS]
                   for name, protocol in (("hf", "hf-only"), ("mf", "lf-to-hf"), ("big", "lf-only"))}
            say(f"  == {dataset} {test}")
            for metric in ("RMSE", "MAE", "MedAE"):
                hf, mf, big = ([accuracy(p[0])[metric] for p in get[k]] for k in ("hf", "mf", "big"))
                slope = [np.log(a / b) / np.log(N_DFT / N_CC) for a, b in zip(hf, big)]
                cells = []
                for r in RATIOS:
                    n = N_CC + N_DFT / r
                    ratio = [m / (h * (n / N_CC) ** -a) for m, h, a in zip(mf, hf, slope)]
                    cells.append(f"r={r:.3g}: {geo_ci(ratio)}")
                even = np.median([N_CC * (h / m) ** (1 / a) for h, m, a in zip(hf, mf, slope)])
                even_r = f"{N_DFT / (even - N_CC):.1f}" if even > N_CC else "none (HF-only never needs more)"
                say(f"     {metric:5s} HF-only 5k {geo_ci(hf)} | 50k-label proxy {geo_ci(big)} | "
                    f"LF->HF {geo_ci(mf)} meV/atom")
                say(f"           LF->HF / equal-cost HF-only  {'  '.join(cells)}  | "
                    f"break-even r (median split) {even_r}")
            for index, signal in ((3, "TU"), (2, "EU")):
                hf, mf, big = ([rel.compute_ause(p[index], p[0]) for p in get[k]] for k in ("hf", "mf", "big"))
                cells = []
                for r in RATIOS:
                    step = np.log10((N_CC + N_DFT / r) / N_CC)
                    difference = [m - (h + (b - h) * step) for m, h, b in zip(mf, hf, big)]
                    cells.append(f"r={r:.3g}: {mean_ci(difference, '{:+.3f}')}")
                say(f"     AUSE {signal} HF-only 5k {np.mean(hf):.3f} | 50k proxy {np.mean(big):.3f} | "
                    f"LF->HF {np.mean(mf):.3f} | LF->HF minus equal-cost HF-only  {'  '.join(cells)}")


def accuracy_vs_ranking():
    """Is better ranking after pretraining more than better accuracy? Five-split means of every ensemble."""
    ensembles = (
        ("HF-only", "hf-only", ""),
        ("HF-only lr3e-3", "hf-only-lr3e-3", ""),
        ("HF-only lr1e-3", "hf-only-lr1e-3", ""),
        ("DFT-only on DFT labels", "lf-only", ""),
        ("DFT-only on CC labels", "lf-to-hf", "lfonly_"),
        ("LF->HF", "lf-to-hf", ""),
        ("LF->HF lr1e-2", "lf-to-hf-lr1e-2", ""),
        ("LF->HF lr1e-4", "lf-to-hf-lr1e-4", ""),
        ("LF->HF beta-NLL", "lf-to-hf-beta-nll", ""),
        ("LF->HF reset head", "lf-to-hf-reset-var", ""),
    )
    single_fidelity = 4  # the first four rows define the single-fidelity trend
    for dataset in DATASETS:
        for test in TESTS:
            points = {}
            for label, protocol, prefix in ensembles:
                cells = [predictions(f"{dataset}/mace-mve/{protocol}", test, s, prefix) for s in SPLITS]
                points[label] = (np.mean([1e3 * p[0].mean() for p in cells]),
                                 np.mean([rel.compute_ause(p[3], p[0]) for p in cells]))
            log_mae = {k: np.log(v[0]) for k, v in points.items()}
            keys = list(points)[:single_fidelity]
            trend = np.polyfit([log_mae[k] for k in keys], [points[k][1] for k in keys], 1)
            r = np.corrcoef(list(log_mae.values()), [v[1] for v in points.values()])[0, 1]
            say(f"  {dataset:13s} {test:3s} AUSE TU of LF->HF {points['LF->HF'][1]:.3f}; single-fidelity trend at the same MAE "
                f"{np.polyval(trend, log_mae['LF->HF']):.3f}; Pearson(log MAE, AUSE) over {len(points)} ensembles {r:.2f}")
            say("       " + "; ".join(f"{k} {v[0]:.2f}/{v[1]:.3f}" for k, v in points.items()) + "  (MAE meV/atom / AUSE TU)")


def few_label_calibration(draws=40, seed=0):
    """One scalar on TU fitted to n CC labels, drawn from the ID test set or from the target (OOD) domain."""
    rng = np.random.default_rng(seed)
    for dataset in DATASETS:
        for protocol in ("hf-only", "lf-to-hf"):
            data = {t: [predictions(f"{dataset}/mace-mve/{protocol}", t, s) for s in SPLITS] for t in TESTS}
            for test in TESTS:
                cells = [f"uncalibrated {geo_ci([ence(p[3], p[0] ** 2) for p in data[test]])}"]
                for source in dict.fromkeys(("id", test)):
                    for n in (20, 50, 200, 1000):
                        per_split = []
                        for s in SPLITS:
                            (es, _, _, ts), (e, _, _, t) = data[source][s], data[test][s]
                            values = []
                            for _ in range(draws):
                                pick = rng.choice(len(es), n, replace=False)
                                keep = np.ones(len(e), bool)
                                if source == test:
                                    keep[pick] = False
                                values.append(ence(np.mean(es[pick] ** 2 / ts[pick]) * t[keep], e[keep] ** 2))
                            per_split.append(np.exp(np.mean(np.log(values))))
                        cells.append(f"{source}-labels n={n}: {geo_ci(per_split)}")
                say(f"  {dataset:13s} {protocol:8s} test {test:3s} ENCE(TU) " + " | ".join(cells))


def fidelity_gap_signal():
    """NEGATIVE. Does |fine-tuned - pretrained prediction| rank the error of the fine-tuned model beyond TU?"""
    from scipy.stats import spearmanr

    for dataset in DATASETS:
        for test in TESTS:
            out = {"Spearman(gap, LF->HF error)": [], "Spearman(TU, LF->HF error)": [],
                   "partial Spearman(gap, LF->HF error | TU)": [], "Spearman(gap, pretrained error)": []}
            for s in SPLITS:
                folder = paths.split_evaluation_dir(f"{dataset}/mace-mve/lf-to-hf", s)
                hf, lf = (rel.read_raw_csv(folder / f"{p}reliability_{test}_nocal_raw.csv") for p in ("", "lfonly_"))
                gap = np.array([(a["pred_energy"] - b["pred_energy"]) ** 2 for a, b in zip(hf, lf)])
                err, err_lf = (np.array([r["sq_error"] for r in rows]) for rows in (hf, lf))
                tu = np.array([r["total_var"] for r in hf])
                a, b, c = spearmanr(gap, err)[0], spearmanr(tu, err)[0], spearmanr(gap, tu)[0]
                partial = (a - b * c) / np.sqrt((1 - b**2) * (1 - c**2))
                for key, value in zip(out, (a, b, partial, spearmanr(gap, err_lf)[0])):
                    out[key].append(value)
            say(f"  {dataset:13s} {test:3s} " + "; ".join(f"{k} {mean_ci(v)}" for k, v in out.items()))


def net_forces(systems=900, per_system=60, seed=0):
    """Net force of the two DFT force sets of ANI-1x (exactly zero for an isolated molecule)."""
    import h5py

    rng = np.random.default_rng(seed)
    unit = 27.211386245988e3  # Ha/A -> meV/A
    net, difference = {"wb97x_tz": [], "wb97x_dz": []}, []
    with h5py.File(paths.DATA / "raw" / "ani1x-release.h5", "r") as f:
        keys = sorted(f)
        rng.shuffle(keys)
        for key in keys[:systems]:
            group = f[key]
            m = group["coordinates"].shape[0]
            index = np.sort(rng.choice(m, size=min(m, per_system), replace=False))
            forces = {k: group[f"{k}.forces"][index].astype(float) * unit for k in net}
            ok = np.isfinite(forces["wb97x_tz"]).all((1, 2)) & np.isfinite(forces["wb97x_dz"]).all((1, 2))
            for k in net:
                net[k].append(np.linalg.norm(forces[k][ok].sum(1), axis=1) / group["atomic_numbers"].shape[0])
            difference.append((forces["wb97x_tz"][ok] - forces["wb97x_dz"][ok]).ravel())
    for k, values in net.items():
        v = np.concatenate(values)
        say(f"  {k}: {v.size} configurations; net force per atom median {np.median(v):.3g}, "
            f"99th percentile {np.quantile(v, .99):.3g} "
            f"meV/A/atom; fraction below 1 meV/A/atom {np.mean(v < 1):.4f}")
    rms = np.sqrt((np.concatenate(difference) ** 2).mean())
    say(f"  RMS difference of force components, def2-TZVPP vs 6-31G*: {rms:.1f} meV/A")


def forces_first_look(split=0):
    """FIRST LOOK, one split. Pretraining stage scored on DFT labels: energies only vs energies + forces."""
    for dataset in DATASETS:
        for test in TESTS:
            cells = []
            for name in (f"{dataset}/mace-mve/lf-only", f"{dataset}-forces/mace-mve/lf-only"):
                p = predictions(name, test, split)
                if p is None:
                    cells.append(None)
                    continue
                error, au, eu, tu = p
                cells.append({**accuracy(error), "AUSE TU": rel.compute_ause(tu, error), "ENCE TU": ence(tu, error**2),
                              "ENCE AU": ence(au, error**2), "ENCE EU": ence(eu, error**2)})
            if None in cells:
                say(f"  {dataset} {test}: not evaluated yet")
            else:
                say(f"  {dataset:13s} {test:3s} " + "; ".join(f"{k} {cells[0][k]:.3g} -> {cells[1][k]:.3g}" for k in cells[0]))
    pattern = re.compile(r"Epoch (\d+): head: Default, loss=\s*(-?[\d.]+), RMSE_E_per_atom=\s*([\d.]+) meV")
    for name in [f"{d}{v}/mace-mve/lf-to-hf" for d in DATASETS for v in ("", "-forces")]:
        best = []
        for member in range(10):
            epochs = pattern.findall(member_log(name, split, member))
            best.append(min((float(loss), float(rmse), int(e)) for e, loss, rmse in epochs))
        rmse, epoch = [b[1] for b in best], [b[2] for b in best]
        say(f"  {name}: CC validation RMSE of single members at their selected epoch, median {np.median(rmse):.2f} "
            f"(range {min(rmse):.2f}-{max(rmse):.2f}) meV/atom; selected epoch median {np.median(epoch):.0f}")


def member_log(experiment, split, member):
    return (paths.logs_dir(experiment, split) / f"mace_run-{member}.log").read_text()


def finetuning_start():
    """CC validation RMSE before the first fine-tuning step, with the current `E0s: average`."""
    runs = [(f"{d}/mace-mve/lf-to-hf", SPLITS) for d in DATASETS]
    runs += [(f"{d}-forces/mace-mve/lf-to-hf", [0]) for d in DATASETS]
    for name, splits in runs:
        start = []
        for split in splits:
            for member in range(10):
                log = member_log(name, split, member)
                found = re.search(r"Initial: .*?RMSE_E_per_atom=\s*([\d.]+) meV", log)
                start.append(float(found.group(1)))
        say(f"  {name}: median {np.median(start):.1f} (range {min(start):.1f}-{max(start):.1f}, {len(start)} members) meV/atom")


SECTIONS = {f.__name__: f for f in (label_gap, equal_cost, accuracy_vs_ranking, few_label_calibration,
                                    fidelity_gap_signal, net_forces, forces_first_look, finetuning_start)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=SECTIONS)
    args = parser.parse_args(argv)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True)
    say(f"Direction diagnostics, {date.today()}, commit {git.stdout.strip()}. "
        "Planning evidence, NOT paper results (see module docstring).")
    say("Intervals: 95% Student t over five splits (geometric for RMSE, MAE, ENCE and ratios).")
    for name in args.only or SECTIONS:
        say(f"\n## {name}: {SECTIONS[name].__doc__.strip().splitlines()[0]}")
        SECTIONS[name]()
    if not args.only:
        OUT.write_text("\n".join(_lines) + "\n")
        print(f"\nwritten {paths.rel(OUT)}")


if __name__ == "__main__":
    main()
