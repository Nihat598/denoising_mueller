"""Known-truth test on 64-frame acquisitions (3 Dec 2026): paper sheets (true retardance ~0) and a quarter-wave plate
in double pass (nominal 180 deg), for every method, against the noise-free value extrapolated from frame averages.

  python scripts/known_truth_64frames.py run       # all methods on 074-078 -> <out>/maps/*.npz + standard_test_scores.csv (~35 min on 2 CPUs; BM3D ~130 s per image)
  python scripts/known_truth_64frames.py analyze   # regions, noise-free extrapolation, metrics -> knowntruth_region_metrics.csv
  python scripts/known_truth_64frames.py figures   # knowntruth_maps.png, knowntruth_bias.png, maps_per_sample/*.png

Options: --out results/known_truth_64frames  --runs runs/n2n (Noise2Noise checkpoints <fold>_<level>/best.pt)

Acquisitions (configs/paths.yaml data_root), all 64 frames, calibration 2026-12-03_165618 (= copy of 2026-11-12_165618):
  074, 075, 076  two stacked white paper sheets at 0, 45, 90 deg      -> region: whole field minus a 20 px border
  077            quarter-wave plate over white paper                  -> region: the bright disc (paper seen through the plate)
  078            quarter-wave plate with white background             -> regions: the disc, and the white strip on the right

Methods: frame 1 alone; plain averages of frames 1..N (N = 8, 16, 32, 64); the three Noise2Noise networks at both levels;
Gaussian, NLM, TV, BM3D at both levels with the calf-brain-tuned parameters (configs/compare_levels_calf.yaml).

Standard test ("run" stage): input = frame 1, reference = mean of frames 33-64 (pipeline.prepare). The 64-frame average
overlaps that reference, so its standard score is meaningless (kept in the CSV, ignore it). The noise model used by the
VST of the intensity path is fitted on the first 8 reference frames (33-40) instead of all 32 (same estimator, fewer pairs)
to fit in 7 GB of RAM.

Known-truth test ("analyze"): Lu-Chipman retardance is biased by noise (away from 0, and down from 180 near 180), and the
bias falls as 1/N with averaging. For each region we fit <|R - nominal|>^2 = d0^2 + c/N on the 8..64-frame averages; d0 is
the noise-free mean deviation (paper ~2.7 deg: real fine structure + ~1 deg net retardance that rotates with the sheets;
plate ~4.1-4.5 deg, i.e. ~175.5 deg). Each method's region-mean deviation is compared with d0.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoising_mueller import pipeline as pl  # noqa: E402
from denoising_mueller.data.io import find_acquisition, load_paths  # noqa: E402
from denoising_mueller.polarimetry.reconstruction import find_calibration, load_calibration  # noqa: E402

NAMES = {"074": "2026-12-03_155602_F_FF_HORAO_0000_074", "075": "2026-12-03_160144_F_FF_HORAO_0000_075",
         "076": "2026-12-03_160328_F_FF_HORAO_0000_076", "077": "2026-12-03_160937_F_FF_HORAO_0000_077",
         "078": "2026-12-03_161128_F_FF_HORAO_0000_078"}
SAMPLES = {"074": ("Paper, two stacked sheets, 0°", "074_paper_two_sheets_0deg"),
           "075": ("Paper, two stacked sheets, 45°", "075_paper_two_sheets_45deg"),
           "076": ("Paper, two stacked sheets, 90°", "076_paper_two_sheets_90deg"),
           "077": ("Quarter-wave plate", "077_quarter_wave_plate"),
           "078": ("Quarter-wave plate with white background", "078_quarter_wave_plate_white_background")}
CLASSICAL = ["gaussian", "nlm", "tv", "bm3d"]
FOLDS = ["slices_test", "cavity_test", "objects_only"]
AVG = [8, 16, 32, 64]
KEEP = ("linR", "azimuth", "totP", "totD")
TRUTH = {"paper": 0.0, "white strip": 0.0, "plate": 180.0}
RSETS = [("074", "paper"), ("075", "paper"), ("076", "paper"), ("078", "white strip"), ("077", "plate"), ("078", "plate")]
ROOT = Path(__file__).resolve().parents[1]


def load_frames64(acq):
    """All frames into one float64 array (N, 16, H, W) without an extra float32 copy."""
    f0 = np.load(acq.frame_files[0])
    fr = np.empty((len(acq.frame_files), f0.shape[2], f0.shape[0], f0.shape[1]), np.float64)
    for i, f in enumerate(acq.frame_files):
        fr[i] = np.moveaxis(np.load(f), -1, 0)
    return fr


def stage_run(out: Path, runs: Path, paths: dict):
    from denoising_mueller.methods.n2n import get_model
    fit = pl.fit_noise_model
    pl.fit_noise_model = lambda fr, valid=None, sat=255.0: fit(fr[:8], valid, sat)   # memory: 8 reference frames
    params = yaml.safe_load(open(ROOT / "configs/compare_levels_calf.yaml"))["methods"]
    (out / "maps").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, name in NAMES.items():
        t0 = time.perf_counter()
        acq = find_acquisition(paths["data_root"], name, 630)
        cd = find_calibration(acq.path, paths["calib_root"])
        p = pl.prepare(name, load_frames64(acq), load_calibration(cd, 630), register_frames=False,
                       subtract_dark=True, sat=255, physical_tol="auto")
        base = dict(acq=k, calibration=cd.name, **p.info)
        print(f"{k}: calib {cd.name}, ref {p.info['ref_frames']}, eval px {p.info['eval_px']}", flush=True)

        def add(level, method, value, I, mm, maps, dt):
            dt = dt if isinstance(dt, dict) else {"denoise": dt, "pipeline": dt}
            tag = f"{level}_{method}" + (f"_{value}" if value != "" else "")
            np.savez_compressed(out / "maps" / f"{k}__{tag}.npz", M11=mm["M11"].astype(np.float32),
                                **{m: np.asarray(maps[m], np.float32) for m in KEEP})
            rows.append({**base, "level": level, "method": method, "value": value, "tag": tag,
                         "time_denoise_s": dt["denoise"], "time_pipeline_s": dt["pipeline"],
                         **pl.score(p, I, mm["nM"], mm["M11"], maps)})
            pd.DataFrame(rows).to_csv(out / "standard_test_scores.csv", index=False)
            print(f"   {tag:28s} nM_RMSE={rows[-1]['nM_RMSE']:.4f} [{dt['denoise']:.1f}s]", flush=True)

        add("baseline", "none", "", *pl.baseline_none(p), 0.0)
        for m in AVG:
            add("baseline", "average", m, *pl.baseline_average(p, m), 0.0)
        for fold in FOLDS:
            for level in ("intensity", "mm"):
                model = get_model(runs / f"{fold}_{level}" / "best.pt", paths.get("n2n_device"))
                model.check_not_trained_on(name)
                add(level, "n2n", fold, *pl.n2n_path(p, model))
        for method in CLASSICAL:
            add("intensity", method, "", *pl.intensity_path(p, method, params[method]["intensity"], vst=True))
            add("mm", method, "", *pl.mm_path(p, method, params[method]["mm"]))
        del p
        print(f"{k} done in {time.perf_counter() - t0:.0f} s", flush=True)


def load_tag(out, k, tag):
    z = np.load(out / "maps" / f"{k}__{tag}.npz")
    return {m: z[m] for m in z.files}


def make_regions(out: Path) -> dict:
    from scipy import ndimage as ndi
    ref = {k: load_tag(out, k, "baseline_average_64") for k in NAMES}
    H, W = ref["074"]["linR"].shape
    xx = np.mgrid[:H, :W][1]
    regions = {}
    for k in ["074", "075", "076"]:
        r = np.zeros((H, W), bool); r[20:-20, 20:-20] = True
        regions[(k, "paper")] = r
    for k in ["077", "078"]:
        bright = (ref[k]["totP"] > 0.75) & (ref[k]["M11"] > 30)
        disc = ndi.binary_erosion(bright & (xx < 430), iterations=10)
        lab, n = ndi.label(disc)
        regions[(k, "plate")] = lab == (1 + int(np.argmax(ndi.sum(disc, lab, range(1, n + 1)))))
        if k == "078":
            strip = ndi.binary_erosion(bright & (xx > 430), iterations=10); strip[:20] = strip[-20:] = False
            regions[(k, "white strip")] = strip
    np.savez_compressed(out / "regions.npz", **{f"{k}__{n}": v for (k, n), v in regions.items()})
    return regions


def load_regions(out: Path) -> dict:
    z = np.load(out / "regions.npz")
    return {tuple(k.split("__")): z[k] for k in z.files}


def noise_free(out, regions, k, rn):
    """Noise-free mean deviation from nominal: fit <|R - nominal|>^2 = d0^2 + c/N on the 8..64-frame averages."""
    reg, t, Ns = regions[(k, rn)], TRUTH[rn], np.array(AVG)
    md = np.array([np.nanmean(np.abs(load_tag(out, k, f"baseline_average_{n}")["linR"][reg] - t)) for n in Ns])
    c, a = np.polyfit(1 / Ns, md ** 2, 1)
    return float(np.sqrt(max(a, 0)))


def stage_analyze(out: Path):
    regions = make_regions(out)
    tags = sorted({f.name.split("__")[1][:-4] for f in (out / "maps").glob("078__*.npz")})
    rows = []
    for k, rn in RSETS:
        reg, t = regions[(k, rn)], TRUTH[rn]
        ref = load_tag(out, k, "baseline_average_64")
        nf = noise_free(out, regions, k, rn)
        for tag in tags:
            m = load_tag(out, k, tag); R = m["linR"][reg]
            rows.append(dict(acq=k, region=rn, tag=tag, n_px=int(reg.sum()),
                             linR_mean=float(np.nanmean(R)), linR_median=float(np.nanmedian(R)),
                             dev_mean=float(abs(np.nanmean(R) - t)), nf_dev=nf,
                             excess=float(abs(np.nanmean(R) - t) - nf),
                             linR_rmse_nominal=float(np.sqrt(np.nanmean((R - t) ** 2))),
                             totP_mean=float(np.nanmean(m["totP"][reg])),
                             totP_rmse_vs64=float(np.sqrt(np.nanmean((m["totP"][reg] - ref["totP"][reg]) ** 2))),
                             totD_mean=float(np.nanmean(m["totD"][reg]))))
        print(f"{k} {rn:11s}: noise-free mean deviation from {t:.0f} deg = {nf:.2f} deg")
    df = pd.DataFrame(rows)
    df.to_csv(out / "knowntruth_region_metrics.csv", index=False)
    df["kind"] = df.region.replace({"white strip": "paper"})
    df["group"] = df.tag.str.replace(r"_n2n_.*", "_n2n", regex=True)
    print(df.pivot_table(index="group", columns="kind", values="dev_mean").round(2).to_string())


def stage_figures(out: Path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "savefig.bbox": "tight", "savefig.dpi": 220})
    regions = load_regions(out)
    df = pd.read_csv(out / "knowntruth_region_metrics.csv", dtype={"acq": str})

    # 1. maps of deviation from nominal (paper 074; plate 078), jet, 0-20 deg
    cols = [("baseline_none", "1 frame"), ("baseline_average_16", "16-frame avg"), ("baseline_average_32", "32-frame avg"),
            ("baseline_average_64", "64-frame avg"), ("mm_n2n_cavity_test", "N2N (MM)"), ("mm_bm3d", "BM3D (MM)")]
    rows = [("074", "paper", (slice(56, 456), slice(104, 504)), "Paper: retardance (°)"),
            ("078", "plate", (slice(127, 377), slice(5, 255)), "Plate: 180° − retardance")]
    fig, axs = plt.subplots(2, 6, figsize=(7.2, 3.05), gridspec_kw=dict(wspace=0.04, hspace=0.32))
    for i, (k, rn, (sy, sx), lab) in enumerate(rows):
        reg = regions[(k, rn)]
        for j, (tag, name) in enumerate(cols):
            R = load_tag(out, k, tag)["linR"]; img = R if rn == "paper" else 180 - R
            ax = axs[i, j]; im = ax.imshow(img[sy, sx], cmap="jet", vmin=0, vmax=20, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            if rn == "plate":
                ax.contour(reg[sy, sx], levels=[0.5], colors="w", linewidths=0.8, linestyles="--")
            ax.set_title(f"{float(np.nanmean(img[reg])):.1f}°", fontsize=7, pad=2)
            if i == 0:
                ax.text(0.5, 1.22, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        axs[i, 0].set_ylabel(f"{lab}\nnoise-free ≈ {noise_free(out, regions, k, rn):.1f}°", fontsize=7)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label("deviation from nominal (°)", fontsize=7)
    fig.savefig(out / "knowntruth_maps.png"); plt.close(fig)

    # 2. region-mean deviation per method vs the noise-free band
    order = [("baseline_average_8", "8-frame avg"), ("baseline_average_16", "16-frame avg"),
             ("baseline_average_32", "32-frame avg"), ("baseline_average_64", "64-frame avg"),
             ("mm_n2n", "N2N (MM)"), ("intensity_n2n", "N2N (intensity)"), ("mm_bm3d", "BM3D (MM)"),
             ("intensity_bm3d", "BM3D (intensity)"), ("mm_nlm", "NLM (MM)"), ("intensity_nlm", "NLM (intensity)"),
             ("mm_tv", "TV (MM)"), ("intensity_tv", "TV (intensity)"), ("mm_gaussian", "Gaussian (MM)"),
             ("intensity_gaussian", "Gaussian (intensity)")]
    d = df.copy()
    d["kind"] = d.region.replace({"white strip": "paper"})
    d["group"] = d.tag.str.replace(r"_n2n_.*", "_n2n", regex=True)
    d = d.groupby(["kind", "acq", "region", "group"], as_index=False)[["dev_mean", "nf_dev"]].mean()
    colour = lambda g: "#0072B2" if "n2n" in g else ("#7f7f7f" if "average" in g else "#b9b9b9")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    ys = np.arange(len(order))[::-1]
    for ax, kind, title in [(axs[0], "paper", "Paper (nominal 0°)"),
                            (axs[1], "plate", "Quarter-wave plate, double pass (nominal 180°)")]:
        dk = d[d.kind == kind]; lo, hi = dk.nf_dev.min(), dk.nf_dev.max()
        ax.axvspan(lo - 0.05, hi + 0.05, color="#cfe3f3", zorder=0, lw=0)
        for y, (g, _) in zip(ys, order):
            v = dk[dk.group == g].dev_mean.values
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.12, 0.12, len(v)), s=14, color=colour(g), zorder=3, lw=0)
            ax.plot([np.median(v)] * 2, [y - 0.3, y + 0.3], color=colour(g), lw=1.5, zorder=2)
        ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel("retardance deviation from nominal (°)")
        ax.set_xlim(0, 13.2); ax.spines[["top", "right"]].set_visible(False)
        ax.text((lo + hi) / 2, ys[0] + 0.9, "noise-free", ha="center", va="bottom", fontsize=7, color="#2b6a9e")
    axs[0].set_yticks(ys); axs[0].set_yticklabels([l for _, l in order]); axs[0].set_ylim(-0.7, len(order) + 0.2)
    fig.savefig(out / "knowntruth_bias.png", dpi=300); plt.close(fig)

    # 3. all maps per sample (retardance, azimuth, depolarization, diattenuation) x 6 columns
    cols3 = [("baseline_none", "1 frame"), ("baseline_average_16", "16-frame average"),
             ("baseline_average_32", "32-frame average"), ("baseline_average_64", "64-frame average"),
             ("mm_n2n_cavity_test", "N2N (MM)"), ("mm_bm3d", "BM3D (MM)")]
    (out / "maps_per_sample").mkdir(exist_ok=True)
    for k, (title, stem) in SAMPLES.items():
        ref = load_tag(out, k, "baseline_average_64")
        dark = ref["M11"] < 0.2 * np.nanpercentile(ref["M11"], 95)          # black mount / background -> grey
        rmax = 20 if k in ("074", "075", "076") else 180
        rws = [("linR", "Linear retardance (°)", "jet", 0, rmax), ("azimuth", "Azimuth (°)", "hsv", 0, 180),
               ("totP", "Depolarization", "jet", 0, 1), ("totD", "Diattenuation", "jet", 0, 0.2)]
        fig, axs = plt.subplots(4, 6, figsize=(10, 6.7), gridspec_kw=dict(wspace=0.03, hspace=0.16))
        for j, (tag, name) in enumerate(cols3):
            m = load_tag(out, k, tag)
            for i, (q, lab, cmap, lo, hi) in enumerate(rws):
                cmo = plt.get_cmap(cmap).copy(); cmo.set_bad("#9a9a9a")
                ax = axs[i, j]
                im = ax.imshow(np.ma.masked_where(dark | ~np.isfinite(m[q]), m[q]), cmap=cmo, vmin=lo, vmax=hi,
                               interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
                if i == 0: ax.set_title(name, fontsize=9)
                if j == 0: ax.set_ylabel(lab, fontsize=8)
                if j == 5:
                    cb = fig.colorbar(im, ax=axs[i, :], fraction=0.015, pad=0.008); cb.ax.tick_params(labelsize=7)
                    if q == "azimuth": cb.set_ticks([0, 45, 90, 135, 180])
        fig.suptitle(f"{title}  (acquisition {k}, 64 frames)", fontsize=10, x=0.02, ha="left", y=0.97)
        fig.savefig(out / "maps_per_sample" / f"maps_{stem}.png", dpi=170); plt.close(fig)
    print("figures written to", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "analyze", "figures", "all"])
    ap.add_argument("--out", default="results/known_truth_64frames")
    ap.add_argument("--runs", default="runs/n2n")
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("run", "all"):
        stage_run(out, Path(a.runs), load_paths(a.paths))
    if a.stage in ("analyze", "all"):
        stage_analyze(out)
    if a.stage in ("figures", "all"):
        stage_figures(out)


if __name__ == "__main__":
    main()
