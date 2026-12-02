#!/usr/bin/env python3
"""
Linear bias b1 against number density for the HOD rows of a rows_perr.py table,
with reference samples drawn as a horizontal band (b1 ± 1σ) crossed by a
vertical line (their n̄).

    python plot_b1_nbar.py rows_ph000_N512.csv --out b1_nbar_ph000_N512

The CSV is the one rows_perr.py writes (columns row, nbar, b1, b1_noise,
b1_sys). The error of a row is its noise error and its fit-choice spread added
in quadrature, as in the tables.

Error bars. They are drawn on the points at their true size, under the
symbols. For the 27 rows on ph000 they are 0.004 to 0.036 in b1, which is less
than the radius of a symbol on this axis, so none of them can be seen. The
script prints how many reach beyond their symbol, the legend says the same, and
a second panel shows the size of every error on a logarithmic axis
(--no-err-panel drops it). --err-scale 10 draws the bars ten times too long,
with a note in the legend, for a quick look.

Default references: the three DESI DR1 LRG bins as analysed by Chudaykin,
Ivanov & Philcox, arXiv:2507.13433v2.
  - n̄ is their Table II, "computed approximately from the inverse power
    spectrum shot-noise": an effective density of the DR1 catalog, not the
    density of the complete LRG sample (about 5e-4 h³/Mpc³ for 0.4 < z < 0.8).
  - b1 is what their Fig. 10 plots. Measured on the figure, the six points sit
    on the Pℓ + B0 + BAO column of their Table VII (mean and 68 % interval) to
    0.001; the caption says Pℓ + B0, which differs by up to 0.03.

      LRG1  0.4 < z < 0.6  z_eff 0.5096  n̄ 2.1e-4  b1 1.923 −0.080 +0.080
      LRG2  0.6 < z < 0.8  z_eff 0.7059  n̄ 2.1e-4  b1 2.112 −0.083 +0.082
      LRG3  0.8 < z < 1.1  z_eff 0.9184  n̄ 1.1e-4  b1 2.288 −0.092 +0.092

--ref LABEL Z NBAR B1 ERR_LO ERR_HI (repeatable, at most three) replaces them;
--no-ref draws none. Writes <out>.png and <out>.pdf.
"""

import argparse
import csv

import numpy as np

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REF_COLORS = ("#257de0", "#f47230", "#00b894")          # three hues that stay apart for colour-blind readers
DESI_DR1_LRG = (("LRG1", 0.5096, 2.1e-4, 1.923, 0.080, 0.080),
                ("LRG2", 0.7059, 2.1e-4, 2.112, 0.083, 0.082),
                ("LRG3", 0.9184, 1.1e-4, 2.288, 0.092, 0.092))
MS, MEW = 5.2, 0.9                                      # symbol of a row: diameter and white edge, in points


def read_rows(fn):
    rows, nbar, b1, err = [], [], [], []
    with open(fn) as f:
        for q in csv.DictReader(f):
            rows.append(int(q["row"]))
            nbar.append(float(q["nbar"]))
            b1.append(float(q["b1"]))
            err.append(float(np.hypot(float(q["b1_noise"]), float(q["b1_sys"]))))
    return np.array(rows), np.array(nbar), np.array(b1), np.array(err)


def place_labels(fig, ax, x, y, texts, blocked, fs):
    """Put each text next to its point where it overlaps no marker and no earlier label (greedy)."""
    fig.canvas.draw()
    px = fig.dpi / 72.0
    P = ax.transData.transform(np.c_[x, y])
    h = fs * 1.15 * px
    m = 3.6 * px
    boxes = [(p[0] - m, p[1] - m, p[0] + m, p[1] + m) for p in P] + list(blocked)

    def hit(b):
        return any(b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3] for c in boxes)

    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    for i in np.argsort(-P[:, 1]):
        w = len(texts[i]) * fs * 0.62 * px
        best = None
        for dist in (5.5, 9.0, 13.0, 18.0):
            for dx, dy in dirs:
                cx = P[i, 0] + dx * (dist * px + w / 2) if dx else P[i, 0]
                cy = P[i, 1] + dy * (dist * px + h / 2) if dy else P[i, 1]
                b = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if not hit(b):
                    best = (dx, dy, dist, b)
                    break
            if best:
                break
        if best is None:
            best = (1, 0, 5.5, (P[i, 0], P[i, 1], P[i, 0] + w, P[i, 1] + h))
        dx, dy, dist, b = best
        boxes.append(b)
        ax.annotate(texts[i], (x[i], y[i]), xytext=(dx * dist, dy * dist), textcoords="offset points", fontsize=fs,
                    color=INK2, ha=("left", "center", "right")[1 - dx], va=("bottom", "center", "top")[1 - dy], zorder=7,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=3) if dist > 9.5 else None)


def log_ticks(axis, lim, candidates):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axis.set_major_locator(FixedLocator([t for t in candidates if lim[0] <= t <= lim[1]]))
    axis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    axis.set_minor_formatter(NullFormatter())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="table written by rows_perr.py")
    ap.add_argument("--out", default="b1_nbar")
    ap.add_argument("--ref", nargs=6, action="append", metavar=("LABEL", "Z", "NBAR", "B1", "ERR_LO", "ERR_HI"),
                    help="reference sample; replaces the DESI DR1 LRG bins")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--ref-name", default="DESI DR1 (arXiv:2507.13433)")
    ap.add_argument("--rows-name", default="HOD rows, AbacusSummit ph000, z = 0.5")
    ap.add_argument("--no-labels", action="store_true", help="do not print the row numbers")
    ap.add_argument("--no-err-panel", action="store_true", help="leave out the panel with the size of the errors")
    ap.add_argument("--err-scale", type=float, default=1.0,
                    help="draw the rows' error bars this many times their size; the legend says so")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    rows, nbar, b1, err = read_rows(a.csv)
    refs = [] if a.no_ref else ([(r[0],) + tuple(float(v) for v in r[1:]) for r in a.ref] if a.ref else list(DESI_DR1_LRG))
    if len(refs) > len(REF_COLORS):
        ap.error("at most %d reference samples" % len(REF_COLORS))
    panel = not a.no_err_panel

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "grid.color": GRID, "grid.linewidth": 0.6, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "mathtext.default": "regular",
                         "pdf.fonttype": 42})

    # layout in inches: x label, [error panel, gap], main panel, titles
    W, left, wax, bottom, hmain, top = 10.4, 0.78, 6.08, 0.68, 4.28, 0.94
    hpan, gap = (1.35, 0.30) if panel else (0.0, 0.0)
    Hf = bottom + hpan + gap + hmain + top
    fig = plt.figure(figsize=(W, Hf))
    ax = fig.add_axes([left / W, (bottom + hpan + gap) / Hf, wax / W, hmain / Hf])
    x = nbar * 1e4
    ax.set_xscale("log")
    ax.set_xlim(x.min() / 1.45, x.max() * 1.45)
    lo_y = min((b1 - err * a.err_scale).min(), min([r[3] - r[4] for r in refs] or [b1.min()]))
    hi_y = max((b1 + err * a.err_scale).max(), max([r[3] + r[5] for r in refs] or [b1.max()]))
    ax.set_ylim(lo_y - 0.09 * (hi_y - lo_y), hi_y + 0.10 * (hi_y - lo_y))
    log_ticks(ax.xaxis, ax.get_xlim(), (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)

    # reference samples: band b1 ± 1σ, line at n̄, and a point with its error bar where they cross
    handles = []
    seen = []
    for (lab, z, nb, b, elo, ehi), c in zip(refs, REF_COLORS):
        ax.axhspan(b - elo, b + ehi, color=c, alpha=0.14, lw=0, zorder=1)
        ax.axhline(b, color=c, lw=1.3, zorder=1.5)
        twin = [s for s in seen if abs(s[1] / nb - 1) < 0.005]
        ax.axvline(nb * 1e4, color=c, lw=1.3, zorder=1.5 + 0.1 * len(twin), ls=(0, (4, 4)) if twin else "-")
        ax.text(1.008, b, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, clip_on=False)
        if twin:
            twin[0][2].set_text(twin[0][2].get_text() + ", " + lab)
        else:
            t = ax.text(nb * 1e4, 0.985, " " + lab, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7.5,
                        zorder=3)
            seen.append((lab, nb, t))
        ax.errorbar([nb * 1e4], [b], yerr=[[elo], [ehi]], fmt="D", ms=6.5, color=c, mec="white", mew=1.3, ecolor=c,
                    elinewidth=1.8, zorder=6)
        e = ("%.2f" % elo) if abs(elo - ehi) < 0.005 else None
        handles.append(Line2D([], [], color=c, lw=1.3, marker="D", ms=6, mec="white", mew=1.0,
                              label="%s, $z_{\\rm eff}$ = %.2f\n$b_1$ = %s,  $\\bar{n}$ = %.2g" % (
                                  lab, z, ("%.2f $\\pm$ %s" % (b, e)) if e else ("$%.2f^{+%.2f}_{-%.2f}$" % (b, ehi, elo)),
                                  nb * 1e4)))

    # the rows: error bars first, the symbols on top of them
    ax.errorbar(x, b1, yerr=err * a.err_scale, fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.0, capthick=1.0, zorder=4)
    ax.plot(x, b1, "o", ms=MS, color=INK, mec="white", mew=MEW, zorder=5)
    fig.canvas.draw()
    per_unit = abs(ax.transData.transform((x[0], 1.0))[1] - ax.transData.transform((x[0], 0.0))[1]) * 72.0 / fig.dpi
    half = err * a.err_scale * per_unit                  # half-lengths on the page, in points
    radius = 0.5 * (MS + MEW)
    nvis = int(np.sum(half > radius))
    print("error bars of the %d rows: b1 errors %.4f to %.4f, drawn x%g = half-lengths %.2f to %.2f pt; a symbol's "
          "radius is %.2f pt, so %d of %d are longer than their symbol" % (len(rows), err.min(), err.max(), a.err_scale,
                                                                           half.min(), half.max(), radius, nvis, len(rows)))
    if not a.no_labels:
        px = fig.dpi / 72.0
        blocked = []                                 # keep the row numbers off the reference lines and diamonds
        (ax0, ay0), (ax1, ay1) = ax.transAxes.transform([(0, 0), (1, 1)])
        for lab, z, nb, b, elo, ehi in refs:
            q = ax.transData.transform([nb * 1e4, b])
            blocked.append((q[0] - 5 * px, q[1] - 5 * px, q[0] + 5 * px, q[1] + 5 * px))
            blocked.append((ax0, q[1] - 1.5 * px, ax1, q[1] + 1.5 * px))
            blocked.append((q[0] - 1.5 * px, ay0, q[0] + 1.5 * px, ay1))
        if a.err_scale != 1:                         # and off the enlarged error bars
            for xi, yi, hi in zip(x, b1, half):
                q = ax.transData.transform([xi, yi])
                blocked.append((q[0] - 2.5 * px, q[1] - hi * px, q[0] + 2.5 * px, q[1] + hi * px))
        place_labels(fig, ax, x, b1, ["%d" % r for r in rows], blocked, 6.8)
    ax.set_ylabel(r"$b_1$", fontsize=10.5)

    # the size of the errors, which the main panel cannot show
    if panel:
        ax.tick_params(labelbottom=False)
        ax2 = fig.add_axes([left / W, bottom / Hf, wax / W, hpan / Hf])
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(ax.get_xlim())
        eref = [v for r in refs for v in r[4:6]]
        ax2.set_ylim(err.min() / 1.7, max([err.max()] + eref) * 1.7)
        if eref:
            ax2.axhspan(min(eref), max(eref), color=AXIS, alpha=0.55, lw=0, zorder=1)
            ax2.text(1.008, np.sqrt(min(eref) * max(eref)), a.ref_name.split(" (")[0], transform=ax2.get_yaxis_transform(),
                     ha="left", va="center", fontsize=7.5, clip_on=False)
        ax2.plot(x, err, "o", ms=MS - 0.8, color=INK, mec="white", mew=MEW, zorder=5)
        for i in (int(np.argmax(err)), int(np.argmin(err))):
            ax2.annotate("%d" % rows[i], (x[i], err[i]), xytext=(5.5, 0), textcoords="offset points", fontsize=6.8,
                         color=INK2, va="center")
        log_ticks(ax2.xaxis, ax2.get_xlim(), (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50))
        log_ticks(ax2.yaxis, ax2.get_ylim(), (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1))
        ax2.grid(True, axis="y")
        ax2.set_axisbelow(True)
        ax2.set_ylabel(r"$1\sigma$ error of $b_1$", fontsize=9)
        axx = ax2
    else:
        axx = ax
    axx.set_xlabel(r"$\bar{n}\ [10^{-4}\,h^3\,{\rm Mpc}^{-3}]$", fontsize=9.5)

    emax = np.ceil(err.max() * 100) / 100
    where = " (sizes: lower panel)" if panel else ""
    if a.err_scale != 1:
        note = "error bars drawn %g$\\times$\ntoo long; true size at most $\\pm$%.2f%s" % (a.err_scale, emax, where)
    elif nvis == 0:
        note = "error bars at most $\\pm$%.2f,\nsmaller than the symbols%s" % (emax, where)
    else:
        note = "error bars at most $\\pm$%.2f,\n%d of %d longer than their symbol%s" % (emax, nvis, len(rows), where)
    head = [Line2D([], [], marker="o", ls="", ms=MS, color=INK, mec="white", mew=MEW,
                   label="%d %s\n$b_1$ from $\\beta_1(k \\to 0)$; %s" % (len(rows), a.rows_name, note))]
    if refs:
        head.append(Line2D([], [], ls="", label=a.ref_name + "\nband: $b_1 \\pm 1\\sigma$; line: $\\bar{n}$"))
    fig.legend(handles=head + handles, loc="upper left", bbox_to_anchor=((left + wax + 0.16) / W, 1 - top / Hf),
               fontsize=8.2, handlelength=1.9, labelspacing=1.05, borderaxespad=0)
    fig.text(left / W, 1 - 0.27 / Hf, a.title or ("Linear bias against number density"
                                                  + (": HOD rows and the DESI DR1 LRG bins" if refs and not a.ref else "")),
             fontsize=12, va="top")
    fig.text(left / W, 1 - 0.60 / Hf, "Numbers next to the points are rows of the HOD parameter table."
             + (" Each reference sample is a band crossed by a line, with a diamond where they meet." if refs else ""),
             fontsize=8.3, color=INK2, va="top")
    fig.savefig(a.out + ".png", dpi=180)
    fig.savefig(a.out + ".pdf")
    print("wrote %s.png and .pdf" % a.out)

    if refs:
        print("\nrows closest to each reference sample (|b1 - b1_ref| in units of its 1 sigma, and nbar / nbar_ref):")
        for lab, z, nb, b, elo, ehi in refs:
            d = np.where(b1 >= b, (b1 - b) / ehi, (b - b1) / elo)
            near = np.argsort(np.hypot(d, np.log(nbar / nb) / np.log(1.5)))[:4]
            print("  %s (z %.2f, nbar %.2g, b1 %.3f): " % (lab, z, nb, b)
                  + "; ".join("row %d (b1 %.3f, %+.1f sigma, nbar x%.2f)" % (rows[i], b1[i], (b1[i] - b) / (ehi if b1[i] >= b else elo),
                                                                              nbar[i] / nb) for i in near))


if __name__ == "__main__":
    main()
