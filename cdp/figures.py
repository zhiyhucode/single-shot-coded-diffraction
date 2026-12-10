import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import torch
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle

COLUMN_WIDTH = 3.5
FONT_DIR = Path(__file__).resolve().parent / "fonts"
PHASE = dict(cmap="twilight", vmin=-np.pi, vmax=np.pi, interpolation="none")
TICKS = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
TICKLABELS = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]


def use_style(font_size=8.0):
    for f in sorted(FONT_DIR.glob("texgyretermes-*.otf")):
        fm.fontManager.addfont(str(f))
    matplotlib.rcParams.update({
        "font.family": "TeX Gyre Termes", "font.size": font_size, "axes.titlesize": "medium",
        "figure.labelsize": "medium", "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.6,
        "savefig.pad_inches": 0.02,
    })


def column_colorbar(fig, mappable, axes, pad_in=0.06, width_in=0.08, margin_in=0.5, **kw):
    axs = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
    w_fig = fig.get_size_inches()[0]
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        rect = list(engine.get().get("rect", (0, 0, 1, 1)))
        engine.set(rect=(rect[0], rect[1], min(rect[2], 1 - margin_in / w_fig), rect[3]))
    fig.canvas.draw()
    fig.set_layout_engine("none")
    boxes = [ax.get_position() for ax in axs]
    x1, y0, y1 = max(b.x1 for b in boxes), min(b.y0 for b in boxes), max(b.y1 for b in boxes)
    cax = fig.add_axes([x1 + pad_in / w_fig, y0, width_in / w_fig, y1 - y0])
    return fig.colorbar(mappable, cax=cax, **kw)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def aligned(x, gt):
    offset = np.angle(np.sum(np.exp(1j * (np.angle(x) - gt))))
    return np.angle(x * np.exp(-1j * offset))


def load_x(path):
    return torch.load(path, weights_only=True, map_location="cpu").squeeze().numpy()


def strip(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def effects_of_regularization(runs, gt, out):
    use_style(7)
    rows = (("fourier", "Fourier"), ("cdp1", r"CDP ($k = 1$)"), ("cdp3", r"CDP ($k = 3$)"))
    p, gap, label_gap, left, top_space, bottom = 0.86, 0.04, 0.30, 0.03, 0.14, 0.02
    grid_h = 3 * p + 2 * gap
    width, height = COLUMN_WIDTH, bottom + grid_h + top_space
    fig = plt.figure(figsize=(width, height))

    def axes_at(x_in, y_in):
        return fig.add_axes([x_in / width, y_in / height, p / width, p / height])

    ax = axes_at(left, bottom + (grid_h - p) / 2)
    ax.imshow(gt, **PHASE)
    ax.set_title("ground truth", pad=3)
    strip(ax)
    x_grid = left + p + label_gap
    for i, (name, label) in enumerate(rows):
        for j, (branch, title) in enumerate((("noreg", "w/o regularization"), ("reg", "w/ regularization"))):
            ax = axes_at(x_grid + j * (p + gap), bottom + (2 - i) * (p + gap))
            path = next((Path(runs) / name / branch).glob("*.pt"))
            im = ax.imshow(aligned(load_x(path), gt), **PHASE)
            strip(ax)
            if i == 0:
                ax.set_title(title, pad=3)
            if j == 0:
                ax.set_ylabel(label, labelpad=4)
    cax = fig.add_axes([(x_grid + 2 * p + gap + 0.06) / width, bottom / height, 0.08 / width, grid_h / height])
    cb = fig.colorbar(im, cax=cax, ticks=TICKS)
    cb.set_ticklabels(TICKLABELS)
    save(fig, Path(out))


def prior_comparison(runs, x_true, out, ratio=0.5, noise=0.1):
    use_style()
    names = [("tv", "TV"), ("bm3d", "BM3D"), ("epll", "EPLL"), ("dncnn", "DnCNN"), ("drunet", "DRUNet"),
             ("mfoe", "MFoE")]
    zoom, r0, c0 = 96, 40, 90
    fig, axes = plt.subplots(2, len(names), figsize=(COLUMN_WIDTH, 1.3), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for j, (name, label) in enumerate(names):
        stem = f"{name}_a{ratio:g}_n{noise:g}"
        x = torch.load(Path(runs) / f"{stem}.pt", weights_only=True)
        d = torch.exp(1j * (torch.angle(x) - torch.angle(x_true)))
        phase = torch.angle(x * torch.exp(-1j * torch.angle(d.mean()))).squeeze().numpy()
        psnr = json.loads((Path(runs) / f"{stem}.json").read_text())["psnr"]
        im = axes[0, j].imshow(phase, **PHASE)
        axes[0, j].set_title(f"{label}\n{psnr:.1f} dB", pad=3)
        axes[0, j].add_patch(Rectangle((c0 - 0.5, r0 - 0.5), zoom, zoom, fill=False, ec="red", lw=0.6))
        axes[1, j].imshow(phase[r0:r0 + zoom, c0:c0 + zoom], **PHASE)
        for spine in axes[1, j].spines.values():
            spine.set_edgecolor("red")
            spine.set_linewidth(0.8)
    for ax in axes.flat:
        strip(ax)
    cb = column_colorbar(fig, im, axes, margin_in=0.42, ticks=TICKS)
    cb.set_ticklabels(TICKLABELS)
    save(fig, Path(out))


def _legend_row(label, **line):
    area = DrawingArea(18, 6)
    area.add_artist(Line2D([0, 9, 18], [3] * 3, markevery=[1], **line))
    return HPacker(children=[area, TextArea(label, textprops=dict(fontsize=7))], align="center", pad=0, sep=4)


def ratio_sweep(curves, out):
    use_style()
    exact_db, exact_row = 100.0, 44.5
    color = {"reg": "C0", "noreg": "C3"}
    style = {"fourier": (":", "s", 1.3), "cdp": ("--", "o", 1.5), "srpr": ("-", "^", 1.8)}
    labels = {"fourier": "Fourier", "cdp": r"CDP ($k = 1$)", "srpr": r"SRPR ($L = 2$)"}
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.6))
    for (model, branch), (x, runs) in curves.items():
        exact = runs >= exact_db
        n_exact = exact.sum(axis=1)
        assert ((n_exact == 0) | (n_exact == runs.shape[1])).all()
        is_exact = n_exact > 0
        mean, lo, hi = runs.mean(axis=1), runs.min(axis=1), runs.max(axis=1)
        y = np.where(is_exact, exact_row, mean)
        ls, mk, ms = style[model]
        ax.plot(x, y, linestyle=ls, marker=mk, markersize=ms, color=color[branch], linewidth=0.7, zorder=2)
        ok = ~is_exact
        ax.errorbar(x[ok], mean[ok], yerr=[mean[ok] - lo[ok], hi[ok] - mean[ok]], fmt="none", capsize=1.5,
                    elinewidth=0.4, capthick=0.4, color=color[branch], zorder=2)
    ax.axhline(42.6, color="0.8", linewidth=0.5, zorder=1)
    blend = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y0 in (42.1, 43.1):
        ax.plot([-0.012, 0.012], [y0 - 0.35, y0 + 0.35], transform=blend, color="black", linewidth=0.6, clip_on=False)
    ax.set_xlim(0, 4.1)
    ax.set_xticks(range(5))
    ax.set_ylim(0, 46)
    ax.set_yticks([0, 10, 20, 30, 40, exact_row], ["0", "10", "20", "30", "40", "exact"])
    ax.set_xlabel(r"Sampling Ratio ($\alpha$)", fontsize=8)
    ax.set_ylabel("PSNR [dB]", fontsize=8)
    ax.tick_params(labelsize=8)
    title = dict(textprops=dict(fontsize=7, fontweight="bold"))
    rows = ([TextArea("Regularization", **title)]
            + [_legend_row(lb, color=color[b], linewidth=0.7) for lb, b in (("with", "reg"), ("without", "noreg"))]
            + [TextArea("Model", **title)]
            + [_legend_row(labels[m], color="black", linestyle=style[m][0], marker=style[m][1],
                           markersize=style[m][2], linewidth=0.7) for m in ("fourier", "cdp", "srpr")])
    legend = AnchoredOffsetbox(loc="center left", child=VPacker(children=rows, align="left", pad=0, sep=2.0), pad=0.4,
                               borderpad=0, frameon=True, bbox_to_anchor=(1.03, 0.5), bbox_transform=ax.transAxes)
    legend.patch.set(edgecolor="0.8", linewidth=0.5, facecolor="white")
    legend.patch.set_boxstyle("round,pad=0,rounding_size=0.2")
    ax.add_artist(legend)
    fig.canvas.draw()
    legend_width = legend.get_window_extent().width / fig.dpi
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y0, (COLUMN_WIDTH * (1 - pos.x0) - legend_width - 0.12) / COLUMN_WIDTH, pos.height])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def ratio_sweep_reconstructions(panels, gt, out):
    use_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(COLUMN_WIDTH, 1.45), constrained_layout=True)
    for ax, (ratio, path, psnr) in zip(axes, panels):
        im = ax.imshow(aligned(load_x(path), gt), **PHASE)
        ax.set_title(rf"$\alpha = {ratio}$, {psnr:.1f} dB")
        strip(ax)
    cb = column_colorbar(fig, im, axes, ticks=TICKS)
    cb.set_ticklabels(TICKLABELS)
    save(fig, Path(out))


def gallery(columns, out, names):
    use_style()
    r_iris, c = 125, 255.5
    yy, xx = np.mgrid[:512, :512]
    iris = ((yy - c) ** 2 + (xx - c) ** 2) <= r_iris ** 2
    win = slice(int(c + 0.5) - r_iris, int(c + 0.5) + r_iris)
    fig, axes = plt.subplots(2, 5, figsize=(COLUMN_WIDTH, 1.62 if names else 1.47), constrained_layout=True)
    fig.get_layout_engine().set(hspace=0.3)
    for j, (label, gt, x) in enumerate(columns):
        ph = np.angle(x)
        off = np.angle(np.mean(np.exp(1j * (ph - gt))[iris]))
        ph = np.angle(np.exp(1j * (ph - off)))
        for i, img in enumerate([gt, ph]):
            im = axes[i, j].imshow(np.where(iris, img, np.nan)[win, win], **PHASE)
        if names:
            axes[0, j].set_title(label, fontsize=8, pad=2)
    for ax in axes.flat:
        strip(ax)
    axes[0, 0].set_ylabel("ground truth")
    axes[1, 0].set_ylabel("reconstruction")
    cb = column_colorbar(fig, im, axes, ticks=TICKS)
    cb.set_ticklabels(TICKLABELS)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def pattern_choice(recons, phi, support_radius, out_gt, out_recons):
    use_style()
    grid = [["iid_3", "iid_5", "iid_8"], ["speckle_3", "speckle_5", "speckle_8"]]
    title = {"iid_3": "independent\n3 px", "iid_5": "independent\n5 px", "iid_8": "independent\n8 px",
             "speckle_3": "speckle\n$g = 2.8$ px", "speckle_5": "speckle\n$g = 4.6$ px",
             "speckle_8": "speckle\n$g = 7.4$ px"}
    ticks, ticklabels = [-math.pi, 0, math.pi], [r"$-\pi$", "0", r"$\pi$"]
    cbar = dict(pad_in=0.05, width_in=0.07, margin_in=0.28)
    cmap = plt.get_cmap("twilight").copy()
    cmap.set_bad("white")
    win = slice(128, 384)
    yy, xx = np.mgrid[:512, :512]
    support = np.sqrt((xx - 255.5) ** 2 + (yy - 255.5) ** 2) <= support_radius
    mask = support[win, win]
    thetas = np.linspace(-math.pi, math.pi, 1441)

    fig, ax = plt.subplots(figsize=(0.32 * COLUMN_WIDTH, 0.95), constrained_layout=True)
    im = ax.imshow(phi, cmap=cmap, vmin=-math.pi, vmax=math.pi, interpolation="none")
    strip(ax)
    cb = column_colorbar(fig, im, ax, ticks=ticks, **cbar)
    cb.ax.set_yticklabels(ticklabels)
    out_gt = Path(out_gt)
    out_gt.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_gt, dpi=200, bbox_inches="tight")
    fig.savefig(out_gt.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(0.66 * COLUMN_WIDTH, 1.75), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            x = recons[p]
            dphi = (np.angle(x[win, win]) - phi)[mask]
            theta = thetas[np.argmin([np.mean(np.angle(np.exp(1j * (dphi - t))) ** 2) for t in thetas])]
            shown = np.angle(x[win, win] * np.exp(-1j * theta))
            shown[~mask] = np.nan
            im = axes[i, j].imshow(shown, cmap=cmap, vmin=-math.pi, vmax=math.pi, interpolation="none")
            axes[i, j].set_title(title[p], pad=3)
            strip(axes[i, j])
    cb = column_colorbar(fig, im, axes, ticks=ticks, **cbar)
    cb.ax.set_yticklabels(ticklabels)
    out_recons = Path(out_recons)
    fig.savefig(out_recons, dpi=200, bbox_inches="tight")
    fig.savefig(out_recons.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_gt} and {out_recons}")
