#!/usr/bin/env python3
"""
Many HOD rows on one box, from the lrgs.py results: n̄ P_err(k, μ) with the fit
of fit_perr.py, the linear bias b1 from the transfer function β1(k), and a check
of the k bins where the per-file environment of abacusutils <= 2.1.2 left spikes.

    python rows_perr.py $PSCRATCH/lrg_hods_phases_envfix/ph000/results \\
        --ph 0 --nmesh 512 --params lrg_params_eq74.npy --out rows_ph000_N512

Arguments are directories (searched recursively) or files; every row that has
both results_AbacusBase_c=0_ph=PH_hod=ROW_z=Z_Nmesh_N.npy and
results_RSD_..._axisrsd_2.npy is used (--rows picks some). Names without '='
and with an upload prefix work too.

Writes
  <out>_perr.png/.pdf   one panel per row: n̄P_err in real space and per μ bin,
                        the fit 1 − D·W(kR)·exp(−k²μ²ℓ_F²) to k <= --kmax (solid;
                        dashed beyond), over the full k range. With up to four
                        rows the panels are large and print D, ℓ_F and R with
                        their errors (--panel W H sets the size)
  <out>_beta1.png/.pdf  one panel per row: β1(k)/b1 in real space with its noise
                        error, (1 + β1)/b1 per μ bin, and the fit that gives b1
  <out>.csv             one line per row with everything printed, plus the HOD
                        parameters when --params is readable
  <out>_old_hodNNNNNN.png/.pdf   with --old: that row before and after

b1. lrgs.py fits δ_g = β1 δ̃1 + β2 δ̃2⊥ + ... in real space (no δ_Z term), so
b1 = β1(k -> 0). In redshift space δ_Z − 3/7 f G2∥ is kept fixed, so b1 = 1 + β1
there, in every μ bin: a cross-check of the catalogs' RSD and of f. Each bin of
β1 has the noise variance P_err / (N_k P_11) (Schmittfull et al., 1811.10640,
eq. 87), with P_11 taken as P_model/β1² and N_k counted on the grid. b1 is a0 of
a0 + a2 k² fitted to k <= 0.1. "sys" is half the range of a0 over five choices
of k_max and polynomial order (0.05 and 0.1 with k²; 0.1, 0.15, 0.2 with k⁴),
which is larger than the noise error for most rows.

Slab bins. A base box is stored in 34 halo files along x. Catalogs made with
abacusutils <= 2.1.2 and B != 0 carry a pattern of period L/34, seen as single
high bins at k = 34, 68, 102, 136 k_f in real space and the lowest μ bin. For
each row the script gives those bins minus the median of their ±4 neighbours,
in units of the Gaussian error of one bin, n̄P_err √(2/N_k); bins more than
8 σ and 3 % high are reported and left out of that row's fit and window means.
--slabs 0 switches this off (a box stored in one file has no such bins).
"""

import argparse
import csv
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_perr import fit, model  # noqa: E402

NAME = re.compile(r"results_(RSD_)?AbacusBase_c=?(\d+)_ph=?(\d+)_hod=?(\d+)_z=?([0-9.]+?)_Nmesh_(\d+)"
                  r"(?:_axisrsd_(\d+))?\.npy$")

COLS = "logM_cut logM1 logsigma alpha alpha_c alpha_s kappa s Acent Asat Bcent Bsat sigma nbar".split()
B1_CHOICES = ((0.10, 2), (0.05, 2), (0.10, 4), (0.15, 4), (0.20, 4))    # (k_max, highest power); the first is quoted

# colours: text and real space in ink, the μ bins one blue light -> dark, new/old blue/orange
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = ("#84b9f3", "#257de0", "#0f4a96")
NEW, OLD = "#257de0", "#f47230"


# --------------------------------------------------------------------------- data
def find_rows(paths, ph, nmesh, axis=2):
    """{row: (real file, rsd file)} for this phase and Nmesh."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for d, _, names in os.walk(p, followlinks=True):
                files += [os.path.join(d, n) for n in names if n.endswith(".npy")]
        else:
            files.append(p)
    real, rsd = {}, {}
    for f in sorted(files):
        m = NAME.search(os.path.basename(f))
        if not m or int(m.group(3)) != ph or int(m.group(6)) != nmesh:
            continue
        if m.group(1):
            if m.group(7) is None or int(m.group(7)) != axis:
                continue
            rsd.setdefault(int(m.group(4)), f)
        else:
            real.setdefault(int(m.group(4)), f)
    for r in sorted(set(real) ^ set(rsd)):
        print("note: row %d has only its %s file: left out" % (r, "real" if r in real else "RSD"))
    return dict((r, (real[r], rsd[r])) for r in sorted(set(real) & set(rsd)))


def mode_counts(nbins, nmesh):
    """Grid modes (k and −k both counted) with |n| in [i − 1/2, i + 1/2), i = 1..nbins.

    These are lrgs.py's k bins: kmin = π/L = k_f/2, dk = k_f."""
    n1 = np.fft.fftfreq(nmesh, 1.0 / nmesh)
    yz = (n1[:, None] ** 2 + n1[None, :] ** 2).ravel()
    cnt = np.zeros(nbins + 2)
    half = nmesh // 2
    for nx in range(half + 1):
        w = 1 if (nx == 0 or (nmesh % 2 == 0 and nx == half)) else 2
        i = np.floor(np.sqrt(nx * nx + yz) + 0.5).astype(np.int64)
        cnt += w * np.bincount(i[i <= nbins + 1], minlength=nbins + 2)[: nbins + 2]
    return cnt[1: nbins + 1]


def gls_poly(k, y, var, kmax, order):
    """Weighted fit of a0 + a2 k² (+ a4 k⁴): coefficients, their errors, chi2, dof."""
    m = (k <= kmax) & np.isfinite(y) & np.isfinite(var) & (var > 0)
    x = k[m] / kmax
    A = np.stack([x ** p for p in range(0, order + 1, 2)], axis=1)
    w = 1.0 / var[m]
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    c = cov @ (A.T @ (w * y[m]))
    chi2 = float(np.sum(w * (y[m] - A @ c) ** 2))
    scale = np.array([kmax ** (-p) for p in range(0, order + 1, 2)])
    return c * scale, np.sqrt(np.diag(cov)) * scale, chi2, int(m.sum()) - A.shape[1]


def poly(c, k):
    return sum(ci * k ** (2 * i) for i, ci in enumerate(c))


def b1_fit(k, beta, var):
    """b1 = a0 of the first choice; 'sys' = half the range of a0 over all choices."""
    fits = [gls_poly(k, beta, var, kmax, order) for kmax, order in B1_CHOICES]
    a0 = [f[0][0] for f in fits]
    return dict(b1=a0[0], stat=fits[0][1][0], sys=0.5 * (max(a0) - min(a0)), chi2=fits[0][2], dof=fits[0][3],
                coef=fits[0][0], all=a0)


def harmonic_bins(nbins, slabs):
    return np.arange(slabs, nbins - 4, slabs) - 1 if slabs > 0 else np.zeros(0, int)


def excess(y, n, i, w=4):
    """y[i] − median of its ±w neighbours, and that in units of median·√(2/n[i])."""
    nb = np.r_[y[max(0, i - w):i], y[i + 1:i + w + 1]]
    nb = nb[np.isfinite(nb)]
    if not len(nb) or not np.isfinite(y[i]):
        return np.nan, np.nan
    med = np.median(nb)
    return float(y[i] - med), float((y[i] - med) / (abs(med) * np.sqrt(2.0 / n[i])))


def analyse(real_fn, rsd_fn, nk_of, a):
    """Everything for one row. nk_of(nbins) gives the mode counts."""
    ra = np.load(real_fn, allow_pickle=True)
    rb = np.load(rsd_fn, allow_pickle=True)
    k, perr, ptrue, pmod, rcc, beta = [np.asarray(ra[i], float) for i in range(6)]
    nbar = float(ra[-1])
    mu_c = np.asarray(rb[1], float)
    perr_s, beta_s = np.asarray(rb[2], float), np.asarray(rb[6], float)
    if not (np.allclose(k, np.asarray(rb[0], float)) and np.isclose(nbar, float(rb[-1]))):
        sys.exit("k grid or nbar differ between %s and %s" % (real_fn, rsd_fn))
    nmu = len(mu_c)
    dmu = np.diff(mu_c).mean() if nmu > 1 else 1.0
    edges = np.clip(np.concatenate([[mu_c[0] - dmu / 2], mu_c + dmu / 2]), 0.0, 1.0)
    kf = 2 * np.pi / a.box
    if np.allclose(k / kf, np.arange(1, len(k) + 1), atol=0.5):
        nk = nk_of(len(k))
    else:                                           # other binning: shell volume
        nk = 4 * np.pi * (k / kf) ** 2 * np.gradient(k / kf)
    R = dict(k=k, nbar=nbar, edges=edges, nmu=nmu, nk=nk, y_real=nbar * perr, y_rsd=nbar * perr_s,
             beta=beta, beta_s=beta_s, rcc=rcc, real_fn=real_fn, rsd_fn=rsd_fn)

    # slab-harmonic bins, and which of them are spikes
    H = harmonic_bins(len(k), a.slabs)
    R["H"] = H
    R["ex_real"] = [excess(R["y_real"], nk, i) for i in H]
    R["ex_mu1"] = [excess(R["y_rsd"][:, 0], nk / nmu, i) for i in H]
    bad = [i for i, e1, e2 in zip(H, R["ex_real"], R["ex_mu1"])
           if any(np.isfinite(z) and z > 8 and d > 0.03 * (y[i] - d) for (d, z), y in ((e1, R["y_real"]), (e2, R["y_rsd"][:, 0])))]
    R["bad"] = np.array(bad, int)
    keep = np.ones(len(k), bool)
    keep[R["bad"]] = False
    R["keep"] = keep

    # n̄P_err fit and window means, without the spike bins
    popt, pe, rms, wrms, _ = fit(k[keep], R["y_real"][keep], edges, R["y_rsd"][keep], a.kmax, a.window)
    R.update(popt=popt, pfit=pe, wrms=wrms)
    win = []
    for lo, hi in zip(a.kedges[:-1], a.kedges[1:]):
        s = keep & (k >= lo) & (k < hi)
        win.append([np.mean(R["y_real"][s])] + [np.nanmean(R["y_rsd"][s, j]) for j in range(nmu)] if s.any()
                   else [np.nan] * (nmu + 1))
    R["win"] = np.array(win)

    # b1 from β1(k -> 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p11 = pmod / beta ** 2
        R["var"] = perr / (nk * p11)
        R["var_s"] = perr_s / ((nk / nmu)[:, None] * p11[:, None])
    R["b1"] = b1_fit(k, beta, R["var"])
    R["b1_s"] = [b1_fit(k, 1.0 + beta_s[:, j], R["var_s"][:, j]) for j in range(nmu)]
    return R


# --------------------------------------------------------------------------- figures
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
             "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
             "grid.color": GRID, "grid.linewidth": 0.6, "text.color": INK, "axes.spines.top": False,
             "axes.spines.right": False, "legend.frameon": False, "mathtext.default": "regular", "pdf.fonttype": 42}
    plt.rcParams.update(style)
    for key in ("xtick", "ytick"):                  # matplotlib >= 3.4: grey tick marks, darker labels
        if key + ".labelcolor" in plt.rcParams:
            plt.rcParams.update({key + ".color": AXIS, key + ".labelcolor": INK2})
    return plt


def mu_colors(nmu):
    if nmu == len(BLUES):
        return list(BLUES)
    from matplotlib.colors import LinearSegmentedColormap
    return [LinearSegmentedColormap.from_list("b", BLUES)(x) for x in np.linspace(0, 1, nmu)]


def save(fig, out, dpi=170):
    fig.savefig(out + ".png", dpi=dpi)
    fig.savefig(out + ".pdf")
    print("wrote %s.png and .pdf" % out)


def grid(plt, n, ncols, pw, ph, spare=True):
    """n panels on shared axes, with a spare slot for the legend, or (spare=False) room for a legend row below.

    Returns fig, the n axes, and the spare axis or None."""
    extra = 1 if spare else 0
    ncols = max(2 if spare else 1, min(ncols, n + extra))
    nrows = int(np.ceil((n + extra) / float(ncols)))
    bottom = 0.55 if spare else 0.98
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols + 0.9, ph * nrows + 1.05 + bottom), sharex=True,
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.62 / fig.get_figwidth(), right=1 - 0.15 / fig.get_figwidth(),
                        bottom=bottom / fig.get_figheight(), top=1 - 1.05 / fig.get_figheight(), wspace=0.09, hspace=0.3)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    for j in range(n):                              # tick labels under the lowest panel of each column
        if j + ncols >= n:
            flat[j].tick_params(labelbottom=True)
    return fig, flat[:n], (flat[n] if spare else None)


def legend_and_labels(fig, spare, handles, ylabel):
    if spare is not None:
        spare.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.5), fontsize=7.5, handlelength=1.6,
                     borderaxespad=0)
        ybase = 0.12
    else:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.08 / fig.get_figheight()), ncol=len(handles),
                   fontsize=8, handlelength=1.6, columnspacing=1.8, borderaxespad=0)
        ybase = 0.55
    fig.text(0.5, ybase / fig.get_figheight(), r"$k\ [h\,{\rm Mpc}^{-1}]$", ha="center", va="bottom", color=INK2, fontsize=9)
    fig.text(0.12 / fig.get_figwidth(), 0.5, ylabel, rotation=90, ha="left", va="center", color=INK2, fontsize=9)


def log_k_axis(ax, lo, hi):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([t for t in (0.001, 0.01, 0.1, 1.0) if lo <= t <= hi]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.xaxis.set_minor_formatter(NullFormatter())


def head(ax, row, text):
    ax.text(0.0, 1.035, "%d" % row, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax.text(1.0, 1.035, text, transform=ax.transAxes, fontsize=7.5, color=INK2, ha="right", va="bottom")


def titles(fig, title, sub):
    x = 0.62 / fig.get_figwidth()
    fig.text(x, 1 - 0.22 / fig.get_figheight(), title, fontsize=11.5, va="top")
    fig.text(x, 1 - 0.50 / fig.get_figheight(), sub, fontsize=8, color=INK2, va="top")


def fig_perr(plt, rows, recs, a, out):
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    nmu = recs[rows[0]]["nmu"]
    colors = [INK] + mu_colors(nmu)
    kny = np.pi * a.nmesh / a.box
    fig, axes, spare = grid(plt, len(rows), a.ncols, a.panel_w, a.panel_h, spare=not a.big)
    ms, lw = (2.8, 1.4) if a.big else (1.9, 1.1)
    kall = np.concatenate([recs[r]["k"] for r in rows])
    yall = np.concatenate([np.r_[recs[r]["y_real"][recs[r]["k"] > 0.012], recs[r]["y_rsd"][recs[r]["k"] > 0.012].ravel()]
                           for r in rows])
    ylo, yhi = np.floor(np.nanmin(yall) * 10 - 0.5) / 10, np.ceil(np.nanmax(yall) * 10 + 0.5) / 10
    one = (1.0 - ylo) / (yhi - ylo)                 # where the line at 1 sits; the fit text goes under it if it is in the way
    ytxt = one - 0.035 if 0.70 < one < 0.99 else 0.96
    for ax, r in zip(axes, rows):
        R = recs[r]
        k = R["k"]
        ax.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(a.kmax, color=AXIS, lw=0.8, zorder=1)
        ys = [R["y_real"]] + [R["y_rsd"][:, j] for j in range(nmu)]
        bins = [(0.0, 0.0)] + [(R["edges"][j], R["edges"][j + 1]) for j in range(nmu)]
        for i, (y, c) in enumerate(zip(ys, colors)):          # real space on top of the μ bins
            ax.plot(k, y, "o", ms=ms, mew=0, color=c, zorder=2.5 if i == 0 else 2)
        kk = np.geomspace(k.min(), min(a.kmax, k.max()), 200)
        kx = np.geomspace(a.kmax, k.max(), 100) if k.max() > a.kmax else None
        for (m1, m2), c in zip(bins, colors):
            ax.plot(kk, model(kk, *R["popt"], m1, m2, a.window), "-", color=c, lw=lw, zorder=3, path_effects=halo)
            if kx is not None:
                ax.plot(kx, model(kx, *R["popt"], m1, m2, a.window), "--", color=c, lw=lw - 0.2, zorder=3, path_effects=halo)
        if len(R["bad"]):
            ax.plot(k[R["bad"]], np.full(len(R["bad"]), 0.96), "v", color=OLD, ms=4, transform=ax.get_xaxis_transform())
        if a.big:                                    # room for the whole fit
            head(ax, r, r"$b_1$ %.3f    $\bar{n}$ %.2f" % (R["b1"]["b1"], R["nbar"] * 1e4))
            ax.text(0.03, ytxt, ("poor fit\n" if R["poor"] else "") + "\n".join(
                r"%s = %.*f $\pm$ %.*f%s" % (nm, nd, v, nd, e, un) for nm, nd, v, e, un in zip(
                    (r"$D$", r"$\ell_F$", r"$R$"), (3, 2, 2), R["popt"], R["pfit"], ("", r" $h^{-1}$Mpc", r" $h^{-1}$Mpc"))),
                transform=ax.transAxes, fontsize=8, color=INK2, ha="left", va="top", linespacing=1.45,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        else:
            head(ax, r, r"$b_1$ %.2f    $\bar{n}$ %.2f" % (R["b1"]["b1"], R["nbar"] * 1e4))
            ax.text(0.97, 0.05, r"$D$ %.2f   $\ell_F$ %.1f" % (R["popt"][0], R["popt"][1]) if not R["poor"] else "poor fit",
                    transform=ax.transAxes, fontsize=7, color=INK2, ha="right", va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    log_k_axis(axes[0], kall.min() * 0.85, max(kall.max(), kny) * 1.04)
    axes[0].set_ylim(ylo, yhi)
    hs = [Line2D([], [], marker="o", ls="", ms=4.5, mew=0, color=INK, label="real space")]
    hs += [Line2D([], [], marker="o", ls="", ms=4.5, mew=0, color=c,
                  label=r"$%.2f \leq \mu < %.2f$" % (recs[rows[0]]["edges"][j], recs[rows[0]]["edges"][j + 1]))
           for j, c in enumerate(colors[1:])]
    hs += [Line2D([], [], color=INK2, lw=1.1, label=r"fit, $k \leq %g$" % a.kmax),
           Line2D([], [], color=INK2, lw=0.9, ls="--", label="fit extrapolated")]
    legend_and_labels(fig, spare, hs, r"$\bar{n}\,P_{\rm err}$")
    titles(fig, a.title or r"$\bar{n}P_{\rm err}(k,\mu)$, ph%03d, $N_{\rm mesh}$ = %d, %d HOD rows" % (a.ph, a.nmesh, len(rows)),
           r"Fit: $1 - D\,W(kR)\,e^{-k^2\mu^2\ell_F^2}$ to $k \leq %g$ (vertical line); the grid's $k_{\rm Nyq}$ = %.2f is "
           r"the right edge. Above each panel: row, $b_1$ from $\beta_1(k \to 0)$, $\bar{n}$ in $10^{-4}\,h^3{\rm Mpc}^{-3}$."
           % (a.kmax, kny))
    save(fig, out + "_perr")
    plt.close(fig)


def fig_beta1(plt, rows, recs, a, out):
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    nmu = recs[rows[0]]["nmu"]
    colors = [INK] + mu_colors(nmu)
    fig, axes, spare = grid(plt, len(rows), a.ncols, a.panel_w, a.panel_h, spare=not a.big)
    ms, lw = (2.8, 1.4) if a.big else (1.9, 1.1)
    kq = B1_CHOICES[0][0]
    for ax, r in zip(axes, rows):
        R = recs[r]
        k, b1 = R["k"], R["b1"]["b1"]
        ax.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(kq, color=AXIS, lw=0.8, zorder=1)
        for j in range(nmu):
            ax.plot(k, (1.0 + R["beta_s"][:, j]) / b1, "o", ms=ms, mew=0, color=colors[j + 1], zorder=2)
        ax.errorbar(k, R["beta"] / b1, yerr=np.sqrt(R["var"]) / b1, fmt="o", ms=ms + 0.2, mew=0, color=INK, ecolor=INK2,
                    elinewidth=0.5, zorder=3)
        kk = np.geomspace(k.min(), kq, 100)
        ax.plot(kk, poly(R["b1"]["coef"], kk) / b1, "-", color=INK, lw=lw, zorder=4, path_effects=halo)
        head(ax, r, r"$b_1$ %.3f $\pm$ %.3f $\pm$ %.3f" % (b1, R["b1"]["stat"], R["b1"]["sys"]))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    log_k_axis(axes[0], recs[rows[0]]["k"].min() * 0.85, a.beta_kplot)
    axes[0].set_ylim(*a.beta_ylim)
    hs = [Line2D([], [], marker="o", ls="", ms=4.5, mew=0, color=INK, label=r"real space, $\beta_1/b_1$")]
    hs += [Line2D([], [], marker="o", ls="", ms=4.5, mew=0, color=c,
                  label=r"$(1+\beta_1)/b_1$, $%.2f \leq \mu < %.2f$" % (recs[rows[0]]["edges"][j], recs[rows[0]]["edges"][j + 1]))
           for j, c in enumerate(colors[1:])]
    hs += [Line2D([], [], color=INK, lw=1.1, label=r"$a_0 + a_2k^2$, $k \leq %g$" % kq)]
    legend_and_labels(fig, spare, hs, r"$\beta_1(k)\,/\,b_1$")
    titles(fig, a.title or r"Linear transfer function $\beta_1(k)$ over its low-$k$ limit $b_1$, ph%03d, $N_{\rm mesh}$ = %d"
           % (a.ph, a.nmesh),
           r"Above each panel: row, then $b_1$ $\pm$ noise $\pm$ half-range over %d fit choices. $b_1$ is $a_0$ of the "
           r"real-space fit (line, up to the vertical line). Error bars: noise, $[P_{\rm err}/(N_kP_{11})]^{1/2}$."
           % len(B1_CHOICES))
    save(fig, out + "_beta1")
    plt.close(fig)


def fig_old(plt, row, N, O, a, out):
    """One row before (O) and after (N): n̄P_err in real space and the lowest μ bin, and β1 at low k."""
    from matplotlib.lines import Line2D
    kf = 2 * np.pi / a.box
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.115, top=0.755, wspace=0.2)
    k = N["k"]
    sel = k <= a.old_kplot
    H = [i for i in N["H"] if k[i] <= a.old_kplot]
    panels = ((r"Real space", N["y_real"], O["y_real"]),
              (r"Redshift space, $%.2f \leq \mu < %.2f$" % (N["edges"][0], N["edges"][1]), N["y_rsd"][:, 0], O["y_rsd"][:, 0]))
    for ax, (ttl, yn, yo) in zip(axes[:2], panels):
        body = sel & np.isfinite(yn) & np.isfinite(yo) & (k > 0.03)       # the frame follows the smooth part
        body[H] = False
        lo, hi = min(yn[body].min(), yo[body].min()), max(yn[body].max(), yo[body].max())
        lo, hi = lo - 0.10 * (hi - lo), hi + 0.30 * (hi - lo)
        for y, c, z in ((yo, OLD, 2), (yn, NEW, 4)):
            ax.plot(k[sel], y[sel], "-", color=c, lw=0.7, zorder=z)
            ax.plot(k[sel], y[sel], "o", color=c, ms=3.2, mew=0.6, mec="white", zorder=z + 1)
        for i in H:
            ax.text(k[i], 1.02, r"%d $k_f$" % int(round(k[i] / kf)), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7.5, color=INK2)
            if yo[i] > hi:                               # above the frame: mark it and give the value
                ax.plot([k[i]], [0.985], "^", color=OLD, ms=6, mew=0, transform=ax.get_xaxis_transform(), zorder=6)
                ax.text(k[i] + 0.012 * a.old_kplot, 0.985, "%.2f" % yo[i], transform=ax.get_xaxis_transform(), ha="left",
                        va="top", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6), zorder=7)
        ax.set_xlim(0, a.old_kplot)
        ax.set_ylim(lo, hi)
        ax.set_title(ttl, fontsize=9.5, loc="left", pad=20)
        ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"$\bar{n}\,P_{\rm err}$")

    ax = axes[2]
    kb, kq = a.old_kbeta, B1_CHOICES[0][0]
    s = (k <= kb) & (k > 0.012)
    ax.axvline(kq, color=AXIS, lw=0.8, zorder=1)
    hs = []
    for R, c, lab, z in ((O, OLD, a.old_label, 2), (N, NEW, a.new_label, 4)):
        ax.errorbar(k[s], R["beta"][s], yerr=np.sqrt(R["var"][s]), fmt="o", ms=3.2, mew=0.6, mec="white", color=c,
                    ecolor=c, elinewidth=0.6, zorder=z)
        kk = np.linspace(0, kq, 100)
        ax.plot(kk, poly(R["b1"]["coef"], kk), "-", color=c, lw=1.4, zorder=z + 1)
        hs.append(Line2D([], [], marker="o", color=c, lw=1.4, ms=4.5, mew=0,
                         label=r"%s: $b_1$ = %.3f $\pm$ %.3f" % (lab, R["b1"]["b1"], R["b1"]["stat"])))
    ax.set_xlim(0, kb)
    yv = np.r_[N["beta"][s], O["beta"][s]]
    ax.set_ylim(yv.min() - 0.10 * np.ptp(yv), yv.max() + 0.05 * np.ptp(yv))
    ax.legend(handles=hs, loc="upper left", fontsize=8.5, handlelength=1.8, borderaxespad=0.3)
    ax.set_title(r"Real-space $\beta_1(k)$; $b_1$ is the fit at $k = 0$", fontsize=9.5, loc="left", pad=20)
    ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    ax.set_ylabel(r"$\beta_1$")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker="o", color=OLD, lw=0.7, ms=4.5, mew=0, label=a.old_label),
                        Line2D([], [], marker="o", color=NEW, lw=0.7, ms=4.5, mew=0, label=a.new_label)],
               loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, fontsize=8.5)
    fig.text(0.055, 0.97, "HOD row %d, ph%03d, $N_{\\rm mesh}$ = %d: before and after" % (row, a.ph, a.nmesh), fontsize=11.5,
             va="top")
    fig.text(0.055, 0.905, r"$\blacktriangle$ with a number: an old point above the frame, and its value. $k_f = 2\pi/L$, and "
             r"$L/%d$ is the spacing of the halo files. Third panel: error bars are the noise; the fit runs to the vertical "
             r"line." % a.slabs, fontsize=8, color=INK2, va="top")
    save(fig, "%s_old_hod%06d" % (out, row))
    plt.close(fig)


# --------------------------------------------------------------------------- tables
def table(rows, recs, params, a, fn):
    nmu = recs[rows[0]]["nmu"]
    wl = ["%g-%g" % (lo, hi) for lo, hi in zip(a.kedges[:-1], a.kedges[1:])]
    head_ = ["row", "nbar", "b1", "b1_noise", "b1_sys", "b1_chi2", "b1_dof"] + ["b1_rsd_mu%d" % (j + 1) for j in range(nmu)] + \
        ["b1_rsd_mu%d_noise" % (j + 1) for j in range(nmu)] + ["D", "D_err", "ellF", "ellF_err", "R", "R_err", "fit_wrms", "fit_ok"]
    for w in wl:
        head_ += ["nPerr_real_k%s" % w] + ["nPerr_mu%d_k%s" % (j + 1, w) for j in range(nmu)]
    H = recs[rows[0]]["H"]
    for i in H:
        head_ += ["z_real_bin%d" % (i + 1), "z_mu1_bin%d" % (i + 1)]
    head_ += ["n_spike_bins"] + (COLS[:-1] if params is not None else [])
    with open(fn, "w") as f:
        w = csv.writer(f)
        w.writerow(head_)
        for r in rows:
            R = recs[r]
            line = [r, "%.6e" % R["nbar"], "%.4f" % R["b1"]["b1"], "%.4f" % R["b1"]["stat"], "%.4f" % R["b1"]["sys"],
                    "%.1f" % R["b1"]["chi2"], R["b1"]["dof"]]
            line += ["%.4f" % x["b1"] for x in R["b1_s"]] + ["%.4f" % x["stat"] for x in R["b1_s"]]
            line += ["%.4f" % v for pair in zip(R["popt"], R["pfit"]) for v in pair] + ["%.4f" % R["wrms"], int(not R["poor"])]
            line += ["%.4f" % v for v in R["win"].ravel()]
            for e1, e2 in zip(R["ex_real"], R["ex_mu1"]):
                line += ["%.2f" % e1[1], "%.2f" % e2[1]]
            line += [len(R["bad"])]
            if params is not None:
                line += ["%.5g" % v for v in params[r, :len(COLS) - 1]] if r < len(params) else [""] * (len(COLS) - 1)
            w.writerow(line)
    print("wrote %s" % fn)


def report(rows, recs, params, a):
    nmu = recs[rows[0]]["nmu"]
    iw = [i for i, (lo, hi) in enumerate(zip(a.kedges[:-1], a.kedges[1:])) if lo < a.kmax <= hi]
    iw = iw[0] if iw else len(a.kedges) - 2
    H = recs[rows[0]]["H"]
    print("\nb1: a0 of a0 + a2 k^2 fitted to the real-space beta_1 at k <= %g; +- noise +- half-range over %d fit choices."
          % (B1_CHOICES[0][0], len(B1_CHOICES)))
    print("1+beta_1 (RSD): the same fit per mu bin; it should equal b1.")
    print("%6s %9s %7s  %-21s %-20s  %-18s  nPerr k %g-%g: real %s  %s" % (
        "row", "nbar e-4", "Bcent" if params is not None else "", "b1", "1+beta1 mu bins", "D     ellF   R", a.kedges[iw], a.kedges[iw + 1],
        " ".join("mu%d" % (j + 1) for j in range(nmu)), ("slab bins, real [sigma]" if len(H) else "")))
    for r in rows:
        R = recs[r]
        bc = "%+.3f" % params[r, COLS.index("Bcent")] if params is not None and r < len(params) else ""
        print("%6d %9.3f %7s  %.3f +-%.3f +-%.3f  %-20s  %.3f %5.2f %5.2f%s  %s  %s%s" % (
            r, R["nbar"] * 1e4, bc, R["b1"]["b1"], R["b1"]["stat"], R["b1"]["sys"], " ".join("%.3f" % x["b1"] for x in R["b1_s"]),
            R["popt"][0], R["popt"][1], R["popt"][2], " *" if R["poor"] else "  ",
            " ".join("%.3f" % v for v in R["win"][iw]), " ".join("%+.1f" % e[1] for e in R["ex_real"]),
            ("   SPIKES at bins %s" % " ".join(str(i + 1) for i in R["bad"])) if len(R["bad"]) else ""))
    if any(recs[r]["poor"] for r in rows):
        print(" * poor fit: mode-weighted rms residual above %.3f. The model is bounded by 1 and these rows go above it "
              "inside the fit range, so D, ell_F and R mean little." % a.poor_rms)
    if len(H):
        zr = np.array([[e[1] for e in recs[r]["ex_real"]] for r in rows])
        zm = np.array([[e[1] for e in recs[r]["ex_mu1"]] for r in rows])
        nb = sum(len(recs[r]["bad"]) for r in rows)
        print("\nslab bins (%s k_f) against their neighbours, all rows: real space rms %.2f sigma, largest %+.1f; lowest mu bin "
              "rms %.2f, largest %+.1f; %d spike bin(s) flagged." % (", ".join(str(i + 1) for i in H),
              np.sqrt(np.nanmean(zr ** 2)), zr.ravel()[np.nanargmax(np.abs(zr))], np.sqrt(np.nanmean(zm ** 2)),
              zm.ravel()[np.nanargmax(np.abs(zm))], nb))


def report_old(row, N, O, a):
    k = N["k"]
    keep = N["keep"] & O["keep"]
    print("\nrow %d: %s -> %s" % (row, a.old_label, a.new_label))
    print("  nbar %.5e -> %.5e" % (O["nbar"], N["nbar"]))
    print("  b1   %.3f +-%.3f -> %.3f +-%.3f   (difference %+.3f)" % (O["b1"]["b1"], O["b1"]["stat"], N["b1"]["b1"],
                                                                     N["b1"]["stat"], N["b1"]["b1"] - O["b1"]["b1"]))
    print("  fit  D %.3f, ell_F %.2f, R %.2f -> D %.3f, ell_F %.2f, R %.2f   (spike bins left out)" % (
        O["popt"][0], O["popt"][1], O["popt"][2], N["popt"][0], N["popt"][1], N["popt"][2]))
    for name, key in (("real space  ", "ex_real"), ("lowest mu   ", "ex_mu1")):
        print("  slab bins, %s old: %s | new: %s   (excess in nPerr, sigma)" % (
            name, " ".join("%+.3f (%+.0f)" % e for e in O[key]), " ".join("%+.3f (%+.1f)" % e for e in N[key])))
    print("  smooth part, new - old (spike bins left out):   k window   real   " + "  ".join("mu%d" % (j + 1) for j in range(N["nmu"]))
          + "   beta_1")
    for lo, hi in zip(a.kedges[:-1], a.kedges[1:]):
        s = keep & (k >= lo) & (k < hi)
        if s.any():
            print("  %30s %5g-%-5g %+.4f  %s  %+.3f" % ("", lo, hi, np.mean((N["y_real"] - O["y_real"])[s]),
                  " ".join("%+.4f" % np.nanmean((N["y_rsd"] - O["y_rsd"])[s, j]) for j in range(N["nmu"])),
                  np.mean((N["beta"] - O["beta"])[s])))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="results directories (searched recursively) or files")
    ap.add_argument("--ph", type=int, default=0)
    ap.add_argument("--nmesh", type=int, default=512)
    ap.add_argument("--box", type=float, default=2000.0)
    ap.add_argument("--rows", type=int, nargs="+", default=None, help="default: every row found")
    ap.add_argument("--params", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "lrg_params_eq74.npy"))
    ap.add_argument("--kmax", type=float, default=0.4, help="n̄P_err fit range")
    ap.add_argument("--window", choices=["gauss", "tophat"], default="gauss")
    ap.add_argument("--kedges", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8])
    ap.add_argument("--slabs", type=int, default=34, help="halo files along x (0: no slab-bin check)")
    ap.add_argument("--poor-rms", type=float, default=0.02, help="flag a fit whose mode-weighted rms residual is above this")
    ap.add_argument("--ncols", type=int, default=7)
    ap.add_argument("--panel", type=float, nargs=2, default=None, metavar=("W", "H"),
                    help="panel size in inches (default 2.3 1.95; 4.3 3.4 for up to four rows, with the whole fit printed)")
    ap.add_argument("--beta-kplot", type=float, default=0.3)
    ap.add_argument("--beta-ylim", type=float, nargs=2, default=[0.85, 1.6])
    ap.add_argument("--old", nargs="+", default=None, help="results of the same rows from the earlier catalogs")
    ap.add_argument("--old-rows", type=int, nargs="+", default=None, help="default: every row found in both")
    ap.add_argument("--old-label", default="abacusutils 2.1.2")
    ap.add_argument("--new-label", default="fixed environment")
    ap.add_argument("--old-kplot", type=float, default=0.5)
    ap.add_argument("--old-kbeta", type=float, default=0.15)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or "rows_ph%03d_N%d" % (a.ph, a.nmesh)

    found = find_rows(a.paths, a.ph, a.nmesh)
    rows = [r for r in (a.rows or sorted(found)) if r in found]
    for r in (a.rows or []):
        if r not in found:
            print("note: row %d not found" % r)
    if not rows:
        sys.exit("no rows with both a real and an RSD result for ph%03d at Nmesh %d" % (a.ph, a.nmesh))
    params = np.load(a.params) if a.params and os.path.exists(a.params) else None
    if params is None:
        print("note: %s not found, so no HOD parameters in the tables" % a.params)

    cache = {}

    def nk_of(nbins):
        if nbins not in cache:
            cache[nbins] = mode_counts(nbins, a.nmesh)
        return cache[nbins]

    def flag(R):
        R["poor"] = bool(R["wrms"] > a.poor_rms)
        return R

    recs = dict((r, flag(analyse(found[r][0], found[r][1], nk_of, a))) for r in rows)
    print("%d row(s), ph%03d, Nmesh %d, box %g: %s" % (len(rows), a.ph, a.nmesh, a.box, " ".join(str(r) for r in rows)))
    report(rows, recs, params, a)
    table(rows, recs, params, a, out + ".csv")

    a.panel_w, a.panel_h = a.panel if a.panel else ((4.3, 3.4) if len(rows) <= 4 else (2.3, 1.95))
    a.big = a.panel_w >= 3.2
    plt = setup()
    fig_perr(plt, rows, recs, a, out)
    fig_beta1(plt, rows, recs, a, out)

    if a.old:
        fo = find_rows(a.old, a.ph, a.nmesh)
        both = [r for r in (a.old_rows or rows) if r in fo and r in recs]
        if not both:
            print("note: --old has none of these rows for ph%03d at Nmesh %d" % (a.ph, a.nmesh))
        for r in both:
            O = flag(analyse(fo[r][0], fo[r][1], nk_of, a))
            report_old(r, recs[r], O, a)
            fig_old(plt, r, recs[r], O, a, out)


if __name__ == "__main__":
    main()
