"""Step 7: turn the saved results into the report's plots, tables and picture audit.

Needs the baseline, attack, both sweeps (with --save-images) and EOT to be finished.
Writes to outputs/figures/. No GPU needed.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, p, snapshot_run
from src.data import load_rgb, write_bytes

SIZES = ["small", "medium", "large"]
SIZE_LABEL = {"small": "Small (under 16 px)", "medium": "Medium (16-32 px)", "large": "Large (32 px or more)"}
SIZE_COLOR = dict(zip(SIZES, ["#257de0", "#f47230", "#00b894"]))
CLEAN, ATTACKED = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FOUND, MISSED = (0, 200, 60), (240, 40, 40)
KEYS = ["image", "x1", "y1", "x2", "y2"]
TOLERANCE = 0.02   # "restores recall" = within 2 points of the best attacked + purified recall

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 160})


def save_figure(fig, path: Path) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    write_bytes(path, buf.getvalue())


def load_results(out: Path, levels: list[float]) -> pd.DataFrame:
    """One row per person; one column of found/missed per condition."""
    files = {"clean": out / "baseline/clean_per_box.csv", "attacked": out / "attack/attacked_per_box.csv"}
    for t in levels:
        files[f"clean_t{t:.2f}"] = out / f"clean_sweep/t{t:.2f}_per_box.csv"
        files[f"attacked_t{t:.2f}"] = out / f"attacked_sweep/t{t:.2f}_per_box.csv"
    base = None
    for name, f in files.items():
        df = pd.read_csv(f)
        if base is None:
            base = df[KEYS + ["height", "bucket", "altitude"]].copy()
        if not df[KEYS].equals(base[KEYS]):
            raise ValueError(f"{f} covers different people from the baseline; rerun that step")
        base[name] = df["found"].astype(bool)
    return base


def save_notebook_data(df: pd.DataFrame, out: Path, fig_dir: Path) -> None:
    """Compact results for notebooks/final_report.ipynb: found/missed per person, without
    images or box positions, plus detection counts per condition."""
    df.drop(columns=KEYS[1:]).to_csv(fig_dir / "per_person.csv", index=False)
    eot = pd.read_csv(out / "eot/eot_per_box.csv")
    eot[["image", "height", "bucket", "altitude", "condition", "found"]].to_csv(
        fig_dir / "per_person_eot.csv", index=False)
    files = [("clean", 0, "baseline/clean_recall.csv"), ("attacked", 0, "attack/attacked_recall.csv")]
    rows = [dict(images=kind, t_star=t, **pd.read_csv(out / f).iloc[-1][["det_per_image", "unmatched_per_image"]])
            for kind, t, f in files]
    for kind in ("clean", "attacked"):
        sweep = pd.read_csv(out / f"{kind}_sweep/{kind}_sweep_recall.csv")
        rows += [dict(images=kind, **r) for r in sweep[sweep.by == "all"][
            ["t_star", "det_per_image", "unmatched_per_image", "seconds_per_image"]].to_dict("records")]
    pd.DataFrame(rows).round(3).to_csv(fig_dir / "detections.csv", index=False)


def recall_ci(df: pd.DataFrame, col: str, n_boot: int = 1000) -> tuple[float, float, float]:
    """Recall and a 95% interval. Resamples whole images, because people in the same
    image are not independent."""
    g = df.groupby("image")[col].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(len(g), size=(n_boot, len(g)))
    boot = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return (df[col].mean(), *np.percentile(boot, [2.5, 97.5]))


def draw_line(ax, df, xs, cols, color, label, label_at=-1, offset=(8, 0)):
    mid, lo, hi = np.array([recall_ci(df, c) for c in cols]).T * 100
    ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0)
    ax.plot(xs, mid, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label=label, solid_capstyle="round")
    ax.annotate(f"{mid[label_at]:.0f}%", (xs[label_at], mid[label_at]), xytext=offset,
                textcoords="offset points", va="center", color=INK, annotation_clip=False)


def plot_clean(df, levels, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = [0] + [t * 100 for t in levels]
    for s in SIZES[::-1]:
        d = df[df.bucket == s]
        draw_line(ax, d, xs, ["clean"] + [f"clean_t{t:.2f}" for t in levels], SIZE_COLOR[s],
                  f"{SIZE_LABEL[s]}, {len(d)} people")
    ax.set(ylim=(0, 100), xticks=xs, xlabel="Noise level (% of 1000 diffusion steps; 0 = not purified)",
           ylabel="People found (%)")
    ax.set_title("Recall on clean images after purification, by person size (bands: 95% intervals)", loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9)
    save_figure(fig, path)


def plot_attacked(df, levels, chosen, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    xs = [0] + [t * 100 for t in levels]
    for ax, s in zip(axes, SIZES):
        d = df[df.bucket == s]
        for kind, color, label, offset in (("clean", CLEAN, "Clean image, purified", (6, 13)),
                                           ("attacked", ATTACKED, "Attacked image, purified", (6, -14))):
            draw_line(ax, d, xs, [kind] + [f"{kind}_t{t:.2f}" for t in levels], color, label,
                      xs.index(chosen * 100), offset)
        ax.axvline(chosen * 100, color=INK2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        ax.set(ylim=(0, 100), xticks=xs, title=SIZE_LABEL[s], xlabel="Noise level (%)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("People found (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle(f"Recall before (0) and after purification; dashed line = chosen level "
                 f"{chosen:.0%}. Bands: 95% intervals",
                 x=0.07, ha="left", y=1.02)
    save_figure(fig, path)


def table_by_group(df, t) -> pd.DataFrame:
    """Table 1: recall in the four conditions at noise level t, by size and altitude."""
    clean_p, att_p = f"clean_t{t:.2f}", f"attacked_t{t:.2f}"
    groups = [("all", "all", df)]
    groups += [(s, "all", df[df.bucket == s]) for s in SIZES]
    groups += [("all", a, df[df.altitude == a]) for a in ("low", "medium", "high")]
    groups += [(s, a, df[(df.bucket == s) & (df.altitude == a)])
               for s in SIZES for a in ("low", "medium", "high")]
    rows = []
    for size, alt, d in groups:
        seen = d[d["clean"]]
        rows.append(dict(size=size, altitude=alt, people=len(d), clean=d["clean"].mean(),
                         clean_purified=d[clean_p].mean(), attacked=d["attacked"].mean(),
                         attacked_purified=d[att_p].mean(),
                         erased_of_found=(~seen[clean_p]).mean()))
    return pd.DataFrame(rows)


def table_eot(out: Path) -> pd.DataFrame:
    """Table 2: attack that ignores purification vs attack that adapts to it."""
    df = pd.read_csv(out / "eot/eot_per_box.csv")
    df["found"] = df["found"].astype(bool)
    rows = [dict(condition=c, size=s, people=len(d), recall=d["found"].mean())
            for c in ("clean", "pgd", "clean+purify", "pgd+purify", "eot+purify")
            for s in ["all"] + SIZES
            for d in [df[(df.condition == c) & ((df.bucket == s) | (s == "all"))]] if len(d)]
    return pd.DataFrame(rows).pivot(index="condition", columns="size", values="recall").reindex(
        ["clean", "pgd", "clean+purify", "pgd+purify", "eot+purify"])[["all"] + SIZES], df


def crop(path, df_img, col, target, size=160, scale=3):
    """Square crop around one person (thick box); green = found, red = missed."""
    img = load_rgb(path)
    h, w = img.shape[:2]
    cx, cy = (target.x1 + target.x2) / 2, (target.y1 + target.y2) / 2
    x0, y0 = int(np.clip(cx - size / 2, 0, w - size)), int(np.clip(cy - size / 2, 0, h - size))
    out = cv2.resize(img[y0:y0 + size, x0:x0 + size], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for r in df_img.itertuples():
        a = (int((r.x1 - x0) * scale) - 2, int((r.y1 - y0) * scale) - 2)
        b = (int((r.x2 - x0) * scale) + 2, int((r.y2 - y0) * scale) + 2)
        thick = 4 if (r.x1, r.y1, r.x2, r.y2) == (target.x1, target.y1, target.x2, target.y2) else 1
        cv2.rectangle(out, a, b, FOUND if getattr(r, col.replace(".", "_")) else MISSED, thick, cv2.LINE_AA)
    return out


def show_cases(cases, columns, df, path, per_row, title):
    """cases: rows of df. columns: (heading, image path function, result column)."""
    d = df.rename(columns=lambda c: c.replace(".", "_"))
    n, k = len(cases), len(columns)
    rows = -(-n // per_row)
    fig, axes = plt.subplots(rows, per_row * k, figsize=(per_row * k * 1.75, rows * 2.1 + 0.4),
                             squeeze=False, layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for i, c in enumerate(cases.itertuples()):
        for j, (head, img_path, col) in enumerate(columns):
            ax = axes[i // per_row, (i % per_row) * k + j]
            ax.imshow(crop(img_path(c.image), d[d.image == c.image], col, c))
            ax.set_title(f"{i + 1}. {c.altitude}, {c.height:.0f} px\n{head}" if j == 0 else f"\n{head}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    save_figure(fig, path)


def main():
    cfg = load_config()
    out, levels = p(cfg["paths"]["outputs"]), cfg["purify"]["t_stars"]
    fig_dir = out / "figures"
    snapshot_run(fig_dir)
    df = load_results(out, levels)
    save_notebook_data(df, out, fig_dir)

    recovered = {t: df[f"attacked_t{t:.2f}"].mean() for t in levels}
    chosen = min(t for t in levels if recovered[t] >= max(recovered.values()) - TOLERANCE)
    print("attacked + purified recall:", {t: round(r, 3) for t, r in recovered.items()})
    print(f"chosen noise level: {chosen} (lowest within {TOLERANCE:.0%} of the best)")

    plot_clean(df, levels, fig_dir / "plot1_clean_recall.png")
    plot_attacked(df, levels, chosen, fig_dir / "plot2_attacked_recall.png")

    t1 = table_by_group(df, chosen)
    t1.round(3).to_csv(fig_dir / "table1_size_altitude.csv", index=False)
    print("\nTable 1 at chosen level\n" + t1.round(3).to_string(index=False))
    pd.concat([table_by_group(df, t).assign(t_star=t) for t in levels]).round(3).to_csv(
        fig_dir / "table1_all_levels.csv", index=False)
    ci = pd.DataFrame([dict(size=s, condition=c, **dict(zip(("recall", "low", "high"), recall_ci(d, c))))
                       for s in ["all"] + SIZES for d in [df if s == "all" else df[df.bucket == s]]
                       for c in df.columns if c.startswith(("clean", "attacked"))])
    ci.round(3).to_csv(fig_dir / "recall_intervals.csv", index=False)
    t2, eot = table_eot(out)
    t2.round(3).to_csv(fig_dir / "table2_adaptive_attack.csv")
    print(f"\nTable 2 ({eot.image.nunique()} crops, {len(eot) // 5} people)\n" + t2.round(3).to_string())

    tag, folder = f"t{chosen:.2f}", f"images_t{chosen:.2f}"
    original = lambda n: p(cfg["paths"]["visdrone_val"]) / "images" / f"{n}.jpg"
    attacked = lambda n: out / "attacked" / f"{n}.png"
    clean_pur = lambda n: out / "clean_sweep" / folder / f"{n}.png"
    att_pur = lambda n: out / "attacked_sweep" / folder / f"{n}.png"

    # Audit: 8 random images per altitude, one random person each. Not hand-picked.
    one_each = df.sample(frac=1, random_state=0).drop_duplicates("image")
    audit = pd.concat([one_each[one_each.altitude == a].head(8) for a in ("low", "medium", "high")])
    show_cases(audit, [("original", original, "clean"), ("attacked", attacked, "attacked"),
                       ("att. + purified", att_pur, f"attacked_{tag}")], df, fig_dir / "audit_24_images.png",
               3, f"24 random images, purified at {chosen:.0%} noise. "
               "Green = found by the detector, red = missed")

    erased = df[(df.bucket == "small") & df["clean"] & ~df[f"clean_{tag}"]]
    rescued = df[(df.bucket == "large") & df["clean"] & ~df["attacked"] & df[f"attacked_{tag}"]]
    print(f"\nsmall people lost after purification: {len(erased)}; large people recovered: {len(rescued)}")
    pick = lambda d: d.sample(frac=1, random_state=0).drop_duplicates("image").head(3)
    if len(erased):
        show_cases(pick(erased), [("original", original, "clean"), ("clean + purified", clean_pur, f"clean_{tag}")],
                   df, fig_dir / "example_small_erased.png", 3,
                   f"Small person (thick box) lost to the detector after purification: 3 random cases of {len(erased)}")
    if len(rescued):
        show_cases(pick(rescued), [("attacked", attacked, "attacked"),
                                   ("att. + purified", att_pur, f"attacked_{tag}")],
                   df, fig_dir / "example_large_recovered.png", 3,
                   f"Large person (thick box) found again after purification: 3 random cases of {len(rescued)}")
    print("saved to", fig_dir)


if __name__ == "__main__":
    main()
