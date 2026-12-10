import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cdp import data, experiment, figures, simulation

RESULTS = ["fig2", "fig3", "fig4", "fig5", "fig8", "table2"]
FIG4_MODELS = {"fourier": 0.5, "cdp": 1, "srpr": 2}
FIG4_RATIOS = [round(k / 10, 1) for k in range(1, 41)]
FIG4_PLOTTED = [0.1] + [round(0.2 * k, 1) for k in range(1, 21)]
FIG4_REPLACED = {1.0: (31, 50), 1.1: (3, 50)}
FIG4_PANELS = [(0.1, 43), (0.4, 40), (1.0, 18)]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("result", choices=RESULTS + ["all"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--ratios", type=float, nargs="+", default=FIG4_RATIOS)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--frameworks", nargs="+", default=list(experiment.FRAMEWORKS))
    p.add_argument("--frames", type=int, default=None)
    return p.parse_args()


def mine(tasks, args):
    return [t for i, t in enumerate(tasks) if i % args.n_shards == args.shard]


# Paper: RTX 3090 (CDP rows) and H100 (Fourier row), PyTorch 2.6. About 10 GPU minutes on an RTX 3090.
def fig2(args):
    out = Path(args.out) / "fig2"
    img, x = simulation.cameraman(args.device)
    prior = simulation.natural_prior("drunet", args.device)
    for name, n_layers, ratio, masks in [("fourier", 0.5, 4.0, 1), ("cdp1", 1, 3.0, 1), ("cdp3", 1, 3.0, 3)]:
        simulation.run_pair(x, n_layers, ratio, 0, prior, out / name, masks=masks, save_x=True, device=args.device)
    for f in sorted(out.rglob("*.json")):
        print(f.relative_to(out), f"{json.loads(f.read_text())['psnr']:.2f} dB")
    figures.effects_of_regularization(out, np.pi * img.squeeze().cpu().numpy(), Path(args.out) / "figures/effects_of_reg.pdf")


# Paper: H100, PyTorch 2.6. About 2 GPU hours on an RTX 3090.
def fig3(args):
    out = Path(args.out) / "fig3"
    _, x = simulation.cameraman(args.device)
    priors = ["tv", "bm3d", "epll", "dncnn", "drunet", "mfoe"]
    cells = [(0.5, 0.1)]
    for name, ratio, noise in mine([(n, r, s) for r, s in cells for n in priors], args):
        simulation.run_prior_comparison(x, name, ratio, noise, out, args.device)
    for ratio, noise in cells:
        row = {n: json.loads((out / f"{n}_a{ratio:g}_n{noise:g}.json").read_text()) for n in priors
               if (out / f"{n}_a{ratio:g}_n{noise:g}.json").exists()}
        print(f"ratio {ratio:g}, noise {noise:g}: " + ", ".join(f"{n} {r['psnr']:.2f} dB" for n, r in row.items()))
        if row:
            print(f"  spectral start {next(iter(row.values()))['psnr_spectral']:.2f} dB")
    if all((out / f"{n}_a0.5_n0.1.json").exists() for n in priors):
        figures.prior_comparison(out, x.cpu(), Path(args.out) / "figures/reg_comparison.pdf")


# Paper: B300 (most runs) with PyTorch 2.14, H200 and H100 (the other runs) with PyTorch 2.6.
# 12000 runs, less than 100 GPU hours on B300.
def fig4(args):
    out = Path(args.out) / "fig4"
    img, x = simulation.cameraman(args.device)
    prior = simulation.natural_prior("drunet", args.device)
    seeds = list(range(args.seeds))
    tasks = [(m, r, s, ("noreg", "reg")) for m in FIG4_MODELS for r in args.ratios for s in seeds]
    tasks += [("srpr", r, s, ("reg",)) for r, (_, s) in FIG4_REPLACED.items() if r in args.ratios]
    for model, ratio, seed, branches in mine(tasks, args):
        save_x = model == "cdp" and (ratio, seed) in FIG4_PANELS
        simulation.run_pair(x, FIG4_MODELS[model], ratio, seed, prior, out / model, branches, save_x=save_x,
                            device=args.device)
    curves = {}
    for model in FIG4_MODELS:
        for branch in ("reg", "noreg"):
            table = {}
            for f in (out / model / branch).glob("*.json"):
                r = json.loads(f.read_text())
                table.setdefault(r["ratio"], {})[r["seed"]] = (r["realized_ratio"], r["psnr"])
            if branch == "reg" and model == "srpr":
                for ratio, (bad, good) in FIG4_REPLACED.items():
                    if ratio in table and good in table[ratio]:
                        table[ratio][bad] = table[ratio].pop(good)
            ratios = [r for r in FIG4_PLOTTED if r in table and all(s in table[r] for s in seeds)]
            if not ratios:
                continue
            curves[model, branch] = (np.array([table[r][0][0] for r in ratios]),
                                     np.array([[table[r][s][1] for s in seeds] for r in ratios]))
            for r in sorted(table):
                if all(s in table[r] for s in seeds):
                    v = np.array([table[r][s][1] for s in seeds])
                    print(f"{model:8s} {branch:5s} ratio {r:.1f}: mean {v.mean():7.2f}, min {v.min():7.2f}, "
                          f"max {v.max():7.2f} dB, above 20 dB {int((v > 20).sum())}")
    if curves:
        figures.ratio_sweep(curves, Path(args.out) / "figures/ratio_sweep_models_psnr.pdf")
    panels = [(r, out / "cdp/reg" / f"a{r:.1f}_s{s:02d}.pt") for r, s in FIG4_PANELS]
    if all(p.exists() for _, p in panels):
        gt = np.pi * np.round(img.squeeze().cpu().numpy() * 255) / 255
        figures.ratio_sweep_reconstructions(
            [(r, p, json.loads(p.with_suffix(".json").read_text())["psnr"]) for r, p in panels], gt,
            Path(args.out) / "figures/ratio_sweep_recons.pdf")


def brno_run(args, framework, frame, save_x=False):
    path = Path(args.out) / "table2" / framework / f"{frame}.json"
    if path.exists():
        return path
    ds = data.Dataset(args.data, "brno")
    signal = ds.signal(frame)
    x_best, _, info = experiment.reconstruct(ds.measurement(frame), signal, ds.mask("speckle_5"), ds.instrument_phase,
                                             ds.shift(frame), experiment.FRAMEWORKS[framework], args.device)
    simulation.write_json(path, dict(frame=frame, framework=framework, **info, **experiment.score(x_best, signal)))
    if save_x:
        torch.save(x_best, path.with_suffix(".pt"))
    return path


# Paper: A100 (MFoE row: A100, H100 and H200), PyTorch 2.6. About 800 GPU hours on A100, 670 of them for MFoE.
def table2(args):
    frames, gallery = data.brno_frames(args.data)
    frames = frames[:args.frames] if args.frames else frames
    tasks = [(fw, f) for fw in args.frameworks for f in frames]
    for fw, f in mine(tasks, args):
        brno_run(args, fw, f, save_x=fw == "RED" and f in gallery.values())
    print(f"{'Framework':14s} {'n':>4s} {'CS':>7s} {'RMSE [rad]':>11s} {'PSNR [dB]':>10s}")
    for fw in args.frameworks:
        rows = [json.loads(p.read_text()) for f in frames if (p := Path(args.out) / "table2" / fw / f"{f}.json").exists()]
        if rows:
            m = {k: np.mean([r[k] for r in rows]) for k in ("cs", "rmse", "psnr")}
            print(f"{fw:14s} {len(rows):4d} {m['cs']:7.4f} {m['rmse']:11.4f} {m['psnr']:10.2f}  "
                  f"max RMSE {max(r['rmse'] for r in rows):.4f}, above 1 rad {sum(r['rmse'] > 1 for r in rows)}")


# Paper: A100, PyTorch 2.6. About 15 GPU minutes on A100.
def fig5(args):
    out = Path(args.out) / "fig5"
    ds = data.Dataset(args.data, "test_signals")
    columns = []
    for sig in ["epfl", "lkb", "mnist", "butterfly", "phantom"]:
        path = out / f"{sig}.pt"
        signal = ds.signal(sig)
        if not path.exists():
            x_best, _, info = experiment.reconstruct(ds.measurement(sig), signal, ds.mask("speckle_5"),
                                                     ds.instrument_phase, ds.shift(sig), experiment.TEST_SIGNALS,
                                                     args.device)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(x_best, path)
            simulation.write_json(path.with_suffix(".json"), dict(signal=sig, **info))
        columns.append((sig, experiment.embed(signal.astype(np.float64))[0], figures.load_x(path)))
    figures.gallery(columns, Path(args.out) / "figures/gallery_testsignals_text_250.pdf", names=False)
    _, gallery = data.brno_frames(args.data)
    bds = data.Dataset(args.data, "brno")
    columns = []
    for line, frame in gallery.items():
        path = brno_run(args, "RED", frame, save_x=True).with_suffix(".pt")
        columns.append((line, experiment.embed(bds.signal(frame).astype(np.float64))[0], figures.load_x(path)))
    figures.gallery(columns, Path(args.out) / "figures/gallery_brno_250.pdf", names=True)


# Paper: B300, PyTorch 2.14. About 2 GPU minutes on B300.
def fig8(args):
    out = Path(args.out) / "fig8"
    ds = data.Dataset(args.data, "pattern_choice")
    phi = ds.signal("shepp_logan")
    recipe = experiment.PATTERN_CHOICE
    recons = {}
    for p in ["iid_3", "iid_5", "iid_8", "speckle_3", "speckle_5", "speckle_8"]:
        path = out / f"{p}.pt"
        if not path.exists():
            out.mkdir(parents=True, exist_ok=True)
            _, x_final, info = experiment.reconstruct(ds.measurement(p), phi, ds.mask(p), ds.instrument_phase,
                                                      ds.shift(p), recipe, args.device)
            torch.save(x_final, path)
            simulation.write_json(path.with_suffix(".json"), dict(pattern=p, **info))
        recons[p] = figures.load_x(path)
    figures.pattern_choice(recons, phi, recipe.support_radius, Path(args.out) / "figures/pattern_choice_gt.pdf",
                           Path(args.out) / "figures/pattern_choice_recons.pdf")


def main():
    args = parse_args()
    if args.result in ("fig5", "fig8", "table2", "all"):
        data.download(args.data)
    for name in RESULTS if args.result == "all" else [args.result]:
        globals()[name](args)


if __name__ == "__main__":
    main()
