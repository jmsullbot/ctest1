#!/usr/bin/env python
"""
bk_multipoles.py -- bispectrum multipoles B0, B2, B4 of a galaxy catalog in a
periodic box, with the estimator and the binning of the PT-challenge analyses:
Ivanov et al. arXiv:2110.10161 and arXiv:2302.04414, used unchanged by Bakx,
Ivanov, Philcox & Vlah arXiv:2507.22110.

  python bk_multipoles.py --selftest
  python bk_multipoles.py --catalog 004259.npy --out bk_ph000_hod4259
  python bk_multipoles.py --combine DIR_OR_FILES... --out bk_hod4259_25phases

Estimator (eq. 3.4 of 2302.04414; FFT form of Scoccimarro 2015):

  B_l(k1,k2,k3) = (2l+1)/N_T  sum over closed triangles q1+q2+q3 = 0, q_i in bin i,
                  of  V^2 d(q1) d(q2) d(q3) L_l(mu of q1),

with d(q) the Fourier coefficients of the galaxy overdensity, N_T the number of
such triangles, mu = q_z/|q| for the fixed line of sight z, and bin 1 the LARGEST
side: k1 >= k2 >= k3 (eq. 96 of 2507.22110; in 2302.04414 the same side is called
k3). The sum is done with FFTs, exactly, on a grid large enough that no aliased
(q1+q2+q3 = a grid vector) triple enters.

Binning (2110.10161, 2507.22110): linear bins of width --dk 0.01 h/Mpc from --kmin
0.01 to --kmax 0.20, [lo, hi). A triangle bin is kept when its bin CENTRES close,
|k1-k2| <= k3 <= k1+k2 ("open" bins are dropped). That gives 805 triangle bins; the
papers use B0 to k = 0.20 and B2, B4 to 0.15 (357 bins); 62 bins lie below 0.08.

As in those papers, the shot noise is NOT subtracted from B. The Poisson
prediction for it, (P1+P2+P3)/nbar + 1/nbar^2 with the measured power and the same
triangle and Legendre weights, is stored next to it (B*_shot), so that B - B_shot is
available. The power-spectrum multipoles are stored with their shot noise too.

Density field: CIC on --nmesh^3 cells with interlacing, divided by the CIC window
(2110.10161). Catalog: the AbacusHOD layout of this repo (fields x y z z_rsd vx vy
vz, centred on 0) or a plain (N, 3|4) array [x y z (z_rsd)]. --los z uses the stored
z_rsd; --los x|y use x + vx * s with s measured from (z_rsd - z)/vz. --space real
gives the real-space B0.

Outputs: <out>.npz (everything) and <out>.txt, <out>_pk.txt (tables).
Needs numpy; scipy (threaded FFTs) and matplotlib (figure of --combine) if present.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

try:
    import scipy.fft as _sfft

    def rfftn(a, workers=1):
        return _sfft.rfftn(a, workers=workers)

    def irfftn(a, s, workers=1):
        return _sfft.irfftn(a, s=s, workers=workers)
except ImportError:                                   # numpy only
    def rfftn(a, workers=1):
        return np.fft.rfftn(a)

    def irfftn(a, s, workers=1):
        return np.fft.irfftn(a, s=s, axes=(0, 1, 2))

ELLS = (0, 2, 4)
T0 = time.time()


def log(msg):
    print("[%6.1f s] %s" % (time.time() - T0, msg), flush=True)


def peak_memory():
    try:
        import resource
        return "; peak memory %.1f GiB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2.0 ** 20)
    except (ImportError, ValueError):
        return ""


def legendre(ell, mu):
    m2 = mu * mu
    if ell == 0:
        return np.ones_like(mu)
    if ell == 2:
        return 1.5 * m2 - 0.5
    if ell == 4:
        return (35.0 * m2 * m2 - 30.0 * m2 + 3.0) / 8.0
    raise ValueError("ell must be 0, 2 or 4")


# ----------------------------------------------------------------- catalog

def read_catalog(path, box=None, los="z", space="rsd"):
    """Positions in [0, L), with the line of sight as the LAST column.

    Returns (pos (N, 3), box, info). Structured catalogs (x y z z_rsd vx vy vz) are
    centred on 0 in this repo; a plain array is [x y z] or [x y z z_rsd].
    """
    cat = np.load(path, mmap_mode="r")
    info = {}
    if cat.dtype.names:
        names = cat.dtype.names
        xyz = np.stack([np.asarray(cat[c], dtype=np.float64) for c in ("x", "y", "z")], axis=1)
        zname = "z_rsd" if "z_rsd" in names else ("zrsd" if "zrsd" in names else None)
        zrsd = np.asarray(cat[zname], dtype=np.float64) if zname else None
        vel = {c: np.asarray(cat["v" + c], dtype=np.float64) for c in "xyz" if "v" + c in names}
    else:
        arr = np.asarray(cat, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (3, 4):
            sys.exit("%s: plain arrays must be (N, 3) [x y z] or (N, 4) [x y z z_rsd]; got %s"
                     % (path, arr.shape))
        xyz = arr[:, :3].copy()
        zrsd = arr[:, 3].copy() if arr.shape[1] == 4 else None
        vel = {}
    if box is None:
        box = box_from_hdf5(path)
        if box is None:
            box = 2000.0
            info["box_note"] = "no box_size attribute found next to the catalog: using 2000 Mpc/h"
    lo, hi = float(xyz.min()), float(xyz.max())
    if hi - lo > box * (1 + 1e-6):
        sys.exit("%s: positions span %.1f, more than the box %.1f" % (path, hi - lo, box))
    if hi - lo < 0.75 * box:
        info["span_note"] = "WARNING positions span only %.1f of the %.1f box" % (hi - lo, box)
    centred = lo < -0.01 * box
    shift = 0.5 * box if centred else 0.0
    info.update(n=len(xyz), centred=centred, lo=lo, hi=hi)

    if space == "rsd":
        ax = "xyz".index(los)
        if los == "z" and zrsd is not None:
            d = zrsd - xyz[:, 2]
            d -= box * np.round(d / box)                       # z_rsd may be wrapped
            if "z" in vel:
                ok = np.abs(vel["z"]) > 1.0
                info["s_fit"] = float(np.median(d[ok] / vel["z"][ok])) if ok.any() else np.nan
        elif zrsd is not None and "z" in vel and los in vel:
            dz = zrsd - xyz[:, 2]
            dz -= box * np.round(dz / box)
            ok = np.abs(vel["z"]) > 1.0
            s = float(np.median(dz[ok] / vel["z"][ok]))        # Mpc/h per km/s, from the catalog itself
            resid = float(np.abs(dz - s * vel["z"]).max())
            if resid > 1e-2:
                sys.exit("%s: z_rsd - z is not vz times a constant (max residual %.3g Mpc/h); "
                         "cannot build the %s line of sight" % (path, resid, los))
            d = s * vel[los]
            info["s_fit"] = s
        else:
            sys.exit("%s: --los %s --space rsd needs %s" % (
                path, los, "a z_rsd column" if los == "z" else "z_rsd, vz and v%s columns" % los))
        info.update(rsd_rms=float(d.std()), rsd_mean=float(d.mean()),
                    rsd_corr=float(np.corrcoef(d, xyz[:, ax])[0, 1]))
        xyz[:, ax] += d
    xyz += shift
    order = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (2, 0, 1)}[los]     # cyclic: LOS last
    pos = np.mod(xyz[:, order], box)
    pos[pos >= box] = 0.0                                              # mod can return L for -1e-17
    return pos, float(box), info


def box_from_hdf5(catalog_path):
    """box_size attribute of an HDF5 shard next to catalogs/ (None if not there)."""
    try:
        import h5py
    except ImportError:
        return None
    d = os.path.dirname(os.path.dirname(os.path.abspath(catalog_path)))
    for f in sorted(glob.glob(os.path.join(d, "*.hdf5"))):
        try:
            with h5py.File(f, "r") as h:
                if "box_size" in h.attrs:
                    return float(h.attrs["box_size"])
        except (OSError, KeyError, ValueError):
            pass
    return None


# ----------------------------------------------------------------- density field

def cic_paint(pos, box, n):
    """Counts of unit-weight points on an n^3 periodic grid, cloud-in-cell."""
    g = pos * (n / box)
    i0 = np.floor(g).astype(np.int64)
    d = g - i0
    i0 %= n
    i1 = (i0 + 1) % n
    idx, wgt = [], []
    for ix, wx in ((i0[:, 0], 1 - d[:, 0]), (i1[:, 0], d[:, 0])):
        for iy, wy in ((i0[:, 1], 1 - d[:, 1]), (i1[:, 1], d[:, 1])):
            for iz, wz in ((i0[:, 2], 1 - d[:, 2]), (i1[:, 2], d[:, 2])):
                idx.append((ix * n + iy) * n + iz)
                wgt.append(wx * wy * wz)
    out = np.bincount(np.concatenate(idx), weights=np.concatenate(wgt), minlength=n ** 3)
    return out.reshape(n, n, n)


def lowk(fk, n, m, big):
    """Modes |n_i| <= m of the rfftn array of an n^3 grid, laid out as the rfftn
    array of a big^3 grid (everything else zero)."""
    if not (m < n / 2 and m < big / 2):
        raise ValueError("lowk: m = %d does not fit grids %d, %d" % (m, n, big))
    idx = np.r_[0:m + 1, -m:0]
    out = np.zeros((big, big, big // 2 + 1), dtype=np.complex128)
    out[np.ix_(idx % big, idx % big, np.arange(m + 1))] = fk[np.ix_(idx % n, idx % n, np.arange(m + 1))]
    return out


def kspace(big, box):
    """|k| and mu = k_z/|k| on the rfftn layout of a big^3 grid, and the weights
    (2 for 0 < n_z < big/2, else 1) that count both k and -k."""
    kf = 2 * np.pi / box
    n1 = np.fft.fftfreq(big, 1.0 / big)
    nz = np.arange(big // 2 + 1, dtype=np.float64)
    n2 = n1[:, None, None] ** 2 + n1[None, :, None] ** 2 + nz[None, None, :] ** 2
    nabs = np.sqrt(n2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(n2 > 0, nz[None, None, :] / nabs, 0.0)
    w = np.full(big // 2 + 1, 2.0)
    w[0] = 1.0
    if big % 2 == 0:
        w[-1] = 1.0
    return kf * nabs, mu, np.broadcast_to(w, n2.shape)


def density_modes(pos, box, nmesh, m, big, workers=1, interlace=True):
    """Fourier coefficients d(k) = (1/N) sum_j exp(-i k.x_j) of the overdensity for
    |n_i| <= m, on the rfftn layout of a big^3 grid; d(0) = 0.

    CIC with interlacing, then division by the CIC window."""
    ngal = len(pos)
    h = box / nmesh
    fk = lowk(rfftn(cic_paint(pos, box, nmesh), workers), nmesh, m, big)
    n1 = np.fft.fftfreq(big, 1.0 / big)
    nz = np.arange(big // 2 + 1, dtype=np.float64)
    if interlace:
        # second grid sampled half a cell away: its modes carry exp(+i k.h/2), and the
        # odd alias images the opposite sign, so the average removes them.
        f2 = lowk(rfftn(cic_paint(np.mod(pos - 0.5 * h, box), box, nmesh), workers), nmesh, m, big)
        ph = np.exp(-1j * np.pi / nmesh * n1)
        phz = np.exp(-1j * np.pi / nmesh * nz)
        fk = 0.5 * (fk + f2 * ph[:, None, None] * ph[None, :, None] * phz[None, None, :])
        del f2
    w1 = np.sinc(n1 / nmesh) ** 2
    wz = np.sinc(nz / nmesh) ** 2
    fk /= (w1[:, None, None] * w1[None, :, None] * wz[None, None, :]) * ngal
    fk[0, 0, 0] = 0.0
    return fk


# ----------------------------------------------------------------- binning

def k_edges(kmin, kmax, dk):
    nb = int(round((kmax - kmin) / dk))
    if nb < 1 or abs(kmin + nb * dk - kmax) > 1e-9:
        sys.exit("(kmax - kmin) must be a multiple of dk")
    return kmin + dk * np.arange(nb + 1)


def triangle_bins(edges):
    """Bin triples (a <= b <= c) whose centres close: k_c <= k_a + k_b.
    Returned with the paper's labels: column 0 = k1 (largest) ... column 2 = k3."""
    cen = 0.5 * (edges[1:] + edges[:-1])
    nb = len(cen)
    tri = [(c, b, a) for a in range(nb) for b in range(a, nb) for c in range(b, nb)
           if cen[c] <= cen[a] + cen[b] + 1e-12]
    return np.array(tri, dtype=int).reshape(-1, 3)


def grid_for(kmax, box, factor=3):
    """Half-size m of the mode cube holding |k| < kmax, and a grid > factor*m
    (factor 3: no aliased triangle) with only small prime factors."""
    m = int(np.floor(kmax * box / (2 * np.pi)))
    big = factor * m + 1
    while True:
        r = big
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1 and big % 2 == 0:
            return m, big
        big += 1


def stack(arrs, big, workers):
    """Real-space fields f(x) = sum_k a(k) exp(i k.x) of several mode arrays, flattened."""
    out = np.empty((len(arrs), big ** 3))
    for i, a in enumerate(arrs):
        out[i] = irfftn(a, (big, big, big), workers).ravel()
    out *= big ** 3
    return out


# ----------------------------------------------------------------- estimators

def bispectrum(dk, box, edges, workers=1, nbar=None, ells=ELLS, verbose=True):
    """Binned bispectrum multipoles of the modes dk (rfftn layout of a big^3 grid,
    big > 3 * largest |n_i| in the bins).

    Returns a dict: tri (bin indices, k1 >= k2 >= k3), kcen, keff, ntri, B{l},
    lmean{l} = (2l+1) <L_l(mu_1)> over the triangles of the bin, and, with nbar,
    the Poisson shot noise B{l}_shot.
    """
    big = dk.shape[0]
    kmag, mu, _ = kspace(big, box)
    vol = box ** 3
    nb = len(edges) - 1
    ibin = np.searchsorted(edges, kmag, side="right") - 1          # [lo, hi)
    ibin[(kmag < edges[0]) | (kmag >= edges[-1])] = -1
    mmax = int(np.floor(edges[-1] * box / (2 * np.pi)))
    if big <= 3 * mmax:
        raise ValueError("grid %d too small for kmax %.3f: need > %d" % (big, edges[-1], 3 * mmax))
    masks = [ibin == b for b in range(nb)]
    leg = {l: legendre(l, mu) for l in ells}
    tri = triangle_bins(edges)
    nt = len(tri)
    res = {"tri": tri, "kcen": 0.5 * (edges[1:] + edges[:-1])[tri]}
    zero = np.zeros_like(dk)

    def fields(values):
        return stack([np.where(m, values, zero) for m in masks], big, workers)

    # --- signal: sum_x F0[a] F0[b] Fl[c], normalised by sum_x D[a] D[b] D[c]
    D = fields(np.ones_like(dk))
    KD = fields(kmag.astype(np.complex128))
    F = {l: fields(dk * leg[l]) for l in ells}
    if 0 not in F:
        F[0] = fields(dk)
    if verbose:
        log("bin fields ready: %d bins on a %d^3 grid, %d triangle bins" % (nb, big, nt))
    ntri = np.zeros(nt)
    keff = np.zeros((nt, 3))
    B = {l: np.zeros(nt) for l in ells}
    # triangles grouped by their two smaller sides (a <= b); the largest (c) runs over rows
    order = {}
    for i, (c, b, a) in enumerate(tri):
        order.setdefault((a, b), []).append((c, i))
    for (a, b), lst in order.items():
        cs = [c for c, _ in lst]
        ii = [i for _, i in lst]
        sl = slice(cs[0], cs[-1] + 1)
        assert cs == list(range(cs[0], cs[-1] + 1))
        dd = D[a] * D[b]
        nt_ab = D[sl] @ dd
        ntri[ii] = nt_ab
        keff[ii, 0] = (KD[sl] @ dd) / nt_ab
        keff[ii, 1] = (D[sl] @ (D[a] * KD[b])) / nt_ab
        keff[ii, 2] = (D[sl] @ (KD[a] * D[b])) / nt_ab
        ff = F[0][a] * F[0][b]
        for l in ells:
            B[l][ii] = (2 * l + 1) * vol ** 2 * (F[l][sl] @ ff) / nt_ab
    res["ntri"] = ntri / big ** 3
    res["keff"] = keff
    for l in ells:
        res["B%d" % l] = B[l]
    del F, KD
    if verbose:
        log("bispectrum sums done")

    # --- mean Legendre weight of each bin, and the Poisson shot noise
    DL = {l: (D if l == 0 else fields(leg[l].astype(np.complex128))) for l in ells}
    lmean = {l: np.zeros(nt) for l in ells}
    if nbar is not None:
        pk = vol * (dk.real ** 2 + dk.imag ** 2)
        Pf = fields(pk.astype(np.complex128))
        PL = {l: (Pf if l == 0 else fields((pk * leg[l]).astype(np.complex128))) for l in ells}
        S = {l: np.zeros(nt) for l in ells}
    for (a, b), lst in order.items():
        cs = [c for c, _ in lst]
        ii = [i for _, i in lst]
        sl = slice(cs[0], cs[-1] + 1)
        dd = D[a] * D[b]
        nt_ab = D[sl] @ dd
        if nbar is not None:
            pd = Pf[a] * D[b] + D[a] * Pf[b]
        for l in ells:
            t0 = DL[l][sl] @ dd
            lmean[l][ii] = (2 * l + 1) * t0 / nt_ab
            if nbar is not None:
                t = PL[l][sl] @ dd + DL[l][sl] @ pd
                S[l][ii] = (2 * l + 1) * (t / nbar - 2.0 * t0 / nbar ** 2) / nt_ab
    for l in ells:
        res["lmean%d" % l] = lmean[l]
        if nbar is not None:
            res["B%d_shot" % l] = S[l]
    if verbose:
        log("shot-noise sums done")
    return res


def power_multipoles(dk, box, edges, ells=ELLS):
    """P_l(k) = (2l+1) <V |d|^2 L_l(mu)> in the bins [lo, hi), shot noise included.
    Returns k_mean, number of modes (k and -k both counted), {l: P_l}."""
    kmag, mu, w = kspace(dk.shape[0], box)
    nb = len(edges) - 1
    ibin = np.searchsorted(edges, kmag, side="right") - 1
    good = (ibin >= 0) & (ibin < nb) & (kmag > 0)
    ib = ibin[good]
    ww = w[good]
    pk = box ** 3 * (dk.real ** 2 + dk.imag ** 2)[good]
    nmodes = np.bincount(ib, weights=ww, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        kmean = np.bincount(ib, weights=ww * kmag[good], minlength=nb) / nmodes
        P = {l: (2 * l + 1) * np.bincount(ib, weights=ww * pk * legendre(l, mu[good]), minlength=nb) / nmodes
             for l in ells}
    return kmean, nmodes, P


def power_kmu(dk, box, nk, nmu=3):
    """P(k, mu) in the shells [i - 1/2, i + 1/2) k_f, i = 1..nk, and nmu equal mu
    bins on [0, 1] (mu = 1 in the last): the layout of the lrgs.py results."""
    kmag, mu, w = kspace(dk.shape[0], box)
    kf = 2 * np.pi / box
    ik = np.floor(kmag / kf + 0.5).astype(int) - 1
    im = np.minimum((mu * nmu).astype(int), nmu - 1)
    good = (ik >= 0) & (ik < nk)
    flat = ik[good] * nmu + im[good]
    ww = w[good]
    pk = box ** 3 * (dk.real ** 2 + dk.imag ** 2)[good]
    n2 = np.bincount(flat, weights=ww, minlength=nk * nmu).reshape(nk, nmu)
    p2 = np.bincount(flat, weights=ww * pk, minlength=nk * nmu).reshape(nk, nmu)
    with np.errstate(invalid="ignore", divide="ignore"):
        return p2.sum(1) / n2.sum(1), p2 / n2, n2


# ----------------------------------------------------------------- one catalog

def measure(a):
    if os.path.exists(a.out + ".npz") and not a.overwrite:
        log("result exists, nothing to do (--overwrite redoes it): %s.npz" % a.out)
        return 0
    edges = k_edges(a.kmin, a.kmax, a.dk)
    warn = []
    out = {}
    for space in (("rsd", "real") if a.space == "both" else (a.space,)):
        pos, box, info = read_catalog(a.catalog, a.box, a.los, space)
        ngal = len(pos)
        nbar = ngal / box ** 3
        for key in ("box_note", "span_note"):
            if key in info:
                log(info[key])
                if "WARNING" in info[key]:
                    warn.append(info[key])
        log("%s: %d galaxies, box %.1f Mpc/h, nbar %.4e (h/Mpc)^3, %s, %s space%s" % (
            os.path.basename(a.catalog), ngal, box, nbar,
            "centred on 0" if info["centred"] else "in [0, L)", space,
            ", line of sight %s" % a.los if space == "rsd" else ""))
        if space == "rsd":
            log("RSD shift along %s: rms %.3f, mean %+.4f Mpc/h, correlation with position %+.3f%s" % (
                a.los, info["rsd_rms"], info["rsd_mean"], info["rsd_corr"],
                "; %.6f Mpc/h per km/s" % info["s_fit"] if "s_fit" in info else ""))
            if info["rsd_rms"] < 0.1 or abs(info["rsd_mean"]) > 0.2 * info["rsd_rms"] or abs(info["rsd_corr"]) > 0.9:
                warn.append("WARNING the RSD shift does not look like a velocity shift (see the line above)")
                log(warn[-1])
        kf = 2 * np.pi / box
        if a.kmax > 0.5 * np.pi * a.nmesh / box:
            sys.exit("kmax %.3f is above half the Nyquist frequency of --nmesh %d; use a finer mesh"
                     % (a.kmax, a.nmesh))
        mb, big = grid_for(a.kmax, box)
        kmax_p = min(a.kmax_p, 0.5 * np.pi * a.nmesh / box)        # at most half the mesh Nyquist
        mp = max(int(np.floor(kmax_p / kf)), mb)
        bigp = 2 * mp + 2
        dkp = density_modes(pos, box, a.nmesh, mp, bigp, a.workers, not a.no_interlace)
        del pos
        log("density modes ready (CIC%s on %d^3; k_f %.5f, mesh Nyquist %.3f)" % (
            "" if a.no_interlace else " + interlacing", a.nmesh, kf, np.pi * a.nmesh / box))
        tag = "" if space == "rsd" else "_real"
        pedges = a.dk_p * np.arange(int(np.floor(kmax_p / a.dk_p + 1e-9)) + 1)
        ells = ELLS if space == "rsd" else (0,)
        kmean, nmodes, P = power_multipoles(dkp, box, pedges, ells)
        out.update({"pk_edges": pedges, "pk_kmean" + tag: kmean, "pk_nmodes": nmodes})
        for l in ells:
            out["P%d%s" % (l, tag)] = P[l]
        nk = int(np.floor(mp - 0.5))
        p1, p2, n2 = power_kmu(dkp, box, nk, a.check_nmu)
        out.update({"shell_k": kf * np.arange(1, nk + 1), "shell_P" + tag: p1,
                    "shell_Pmu" + tag: p2, "shell_nmodes": n2})
        res = bispectrum(lowk(dkp, bigp, mb, big), box, edges, a.workers, nbar, ells)
        del dkp
        for key, val in res.items():
            out[key + tag if key[0] in "Bl" else key] = val
        out.update(nbar=nbar, ngal=ngal, box=box)
    out.update(k_edges=edges, nmesh=a.nmesh, grid=big, los=a.los, space=a.space,
               catalog=os.path.abspath(a.catalog), interlaced=not a.no_interlace)
    if a.check_lrgs:
        ok = check_lrgs(out, a.check_lrgs, a.check_tol)
        out["lrgs_check_ok"] = ok
        if not ok:
            warn.append("WARNING the power spectrum does not match the lrgs.py result")
    if a.check_lrgs and a.check_fatal and not out["lrgs_check_ok"]:
        # no result file: a later run must measure and compare again
        print("ERROR the power spectrum of this catalog does not match its lrgs.py result (lines above); "
              "no result was written", flush=True)
        return 1
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    np.savez(a.out + ".tmp.npz", **out)
    os.replace(a.out + ".tmp.npz", a.out + ".npz")
    write_tables(a.out, out)
    log("done: %d triangle bins%s; wrote %s.npz, .txt, _pk.txt" % (len(out["tri"]), peak_memory(), a.out))
    for w in warn:
        print(w, flush=True)
    return 0


def write_tables(prefix, out):
    spaces = [t for t in ("", "_real") if "B0" + t in out]
    cols = [out["kcen"], out["keff"], out["ntri"][:, None]]
    names = ["k1", "k2", "k3", "k1_eff", "k2_eff", "k3_eff", "N_tri"]
    for t in spaces:
        for l in ELLS:
            for key in ("B%d%s" % (l, t), "B%d_shot%s" % (l, t)):
                if key in out:
                    cols.append(out[key][:, None])
                    names.append(key)
    head = ("bispectrum multipoles, estimator of 2302.04414 eq. (3.4); k1 >= k2 >= k3 are bin centres,\n"
            "L_l is taken on k1; B in (Mpc/h)^6, shot noise NOT subtracted; B*_shot = Poisson prediction\n"
            "catalog %s\nbox %.2f  nbar %.6e  ngal %d  nmesh %d  los %s  bins [lo, hi) of width %.4g from %.4g\n%s"
            % (out["catalog"], out["box"], out["nbar"], out["ngal"], out["nmesh"], out["los"],
               out["k_edges"][1] - out["k_edges"][0], out["k_edges"][0], "  ".join(names)))
    np.savetxt(prefix + ".txt", np.hstack(cols), fmt="%.8e", header=head)
    pe = out["pk_edges"]
    cols = [pe[:-1], pe[1:], out.get("pk_kmean", out.get("pk_kmean_real")), out["pk_nmodes"]]
    names = ["k_lo", "k_hi", "k_mean", "N_modes"]
    for t in ("", "_real"):
        for l in ELLS:
            if "P%d%s" % (l, t) in out:
                cols.append(out["P%d%s" % (l, t)])
                names.append("P%d%s" % (l, t))
    head = ("power spectrum multipoles (2l+1)<V|d|^2 L_l>, (Mpc/h)^3; shot noise 1/nbar = %.6e NOT subtracted\n%s"
            % (1.0 / out["nbar"], "  ".join(names)))
    np.savetxt(prefix + "_pk.txt", np.column_stack(cols), fmt="%.8e", header=head)


def check_lrgs(out, files, tol):
    """Compare P(k) and P(k, mu) with the P_true columns of lrgs.py result files
    (real-space file and/or RSD file), shell by shell."""
    kf = 2 * np.pi / out["box"]
    ok = True
    for f in files:
        r = np.load(f, allow_pickle=True)
        k = np.asarray(r[0], dtype=float)
        rsd = np.ndim(r[2]) == 2
        tag = "" if rsd else "_real"
        if "shell_P" + tag not in out:
            log("lrgs check: %s is a %s-space result but this run has no %s-space field: skipped"
                % (os.path.basename(f), "redshift" if rsd else "real", "redshift" if rsd else "real"))
            continue
        if not np.allclose(k[:5] / kf, np.arange(1, 6), atol=1e-3):
            log("lrgs check: %s has k bins that are not k_f shells: skipped" % os.path.basename(f))
            continue
        ref = np.asarray(r[3 if rsd else 2], dtype=float)
        mine = out["shell_Pmu" + tag] if rsd else out["shell_P" + tag]
        if rsd and ref.shape[1] != mine.shape[1]:
            log("lrgs check: %s has %d mu bins, this run %d (--check-nmu): skipped"
                % (os.path.basename(f), ref.shape[1], mine.shape[1]))
            continue
        n = min(len(ref), len(mine))
        kk = np.arange(1, n + 1) * kf
        sel = (kk >= 0.02) & (kk < min(0.2, n * kf))
        ratio = mine[:n][sel] / ref[:n][sel]
        ratio = ratio[np.isfinite(ratio)]
        dn = abs(float(r[-1]) / out["nbar"] - 1)
        dev = np.abs(ratio - 1)
        nbad = int((dev > tol).sum())
        # the mean must agree; single (k, mu) bins may differ when modes that sit exactly
        # on a mu-bin edge are assigned differently, so a few of those are tolerated
        good = abs(ratio.mean() - 1) < 0.25 * tol and dn < 1e-3 and nbad <= (0.1 * ratio.size if rsd else 0)
        ok = ok and good
        log("lrgs check %s %s: P ratio at 0.02 <= k < 0.2: mean %.5f, largest deviation %.2e, %d of %d bins "
            "beyond %.0e; nbar ratio - 1 = %.1e (%s)" % (
                "RSD" if rsd else "real", "ok" if good else "MISMATCH", ratio.mean(), dev.max(), nbad, ratio.size,
                tol, dn, os.path.basename(f)))
    return ok


# ----------------------------------------------------------------- phases

def combine(a):
    files = []
    for p in a.combine:
        if os.path.isdir(p):
            for d, _, names in os.walk(p, followlinks=True):
                files += [os.path.join(d, n) for n in names if n.startswith("bk_") and n.endswith(".npz")]
        else:
            files.append(p)
    files = sorted(f for f in set(files) if a.match in os.path.basename(f))
    runs = []
    for f in list(files):
        r = np.load(f, allow_pickle=False)
        if "nphase" in r.files or "tri" not in r.files:               # a combined file, or not ours
            files.remove(f)
        else:
            runs.append(r)
    if len(runs) < 2:
        sys.exit("--combine needs at least two result files (found %d)" % len(runs))
    ref = runs[0]

    def spectra(r):
        return sorted(k for k in r.files if k[0] in "BP" and k[1:2].isdigit())

    for f, r in zip(files, runs):
        if not (np.array_equal(r["tri"], ref["tri"]) and np.allclose(r["k_edges"], ref["k_edges"])
                and float(r["box"]) == float(ref["box"]) and str(r["los"]) == str(ref["los"])
                and spectra(r) == spectra(ref)):
            sys.exit("%s has other bins, box, line of sight or spectra than %s" % (f, files[0]))
    n = len(runs)
    out = {k: ref[k] for k in ("tri", "kcen", "k_edges", "pk_edges", "pk_nmodes", "box", "los", "nmesh")}
    out["files"] = np.array(files)
    out["nphase"] = n
    out["nbar_all"] = np.array([float(r["nbar"]) for r in runs])
    out["nbar"] = out["nbar_all"].mean()
    tags = [t for t in ("", "_real") if "B0" + t in ref.files]
    for k in ref.files:
        if not (k[0] in "BP" and k[1:2].isdigit() or k.startswith(("lmean", "pk_kmean")) or k in ("keff", "ntri")):
            continue
        x = np.array([r[k] for r in runs])
        out[k] = x.mean(0)
        if k[0] in "BP":
            out[k + "_std"] = x.std(0, ddof=1)
        if k[0] == "B" and "shot" not in k:
            out[k + "_all"] = x
    for t in tags:
        for l in ELLS:
            if "B%d%s" % (l, t) in ref.files:
                x = np.array([r["B%d%s" % (l, t)] - r["B%d_shot%s" % (l, t)] for r in runs])
                out["B%d_noshot%s" % (l, t)] = x.mean(0)
                out["B%d_noshot%s_std" % (l, t)] = x.std(0, ddof=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out + ".npz", **out)
    cols = [out["kcen"], out["keff"], out["ntri"][:, None]]
    names = ["k1", "k2", "k3", "k1_eff", "k2_eff", "k3_eff", "N_tri"]
    for t in tags:
        for l in ELLS:
            for k in ("B%d%s" % (l, t), "B%d%s_std" % (l, t), "B%d_shot%s" % (l, t),
                      "B%d_noshot%s" % (l, t), "B%d_noshot%s_std" % (l, t)):
                if k in out:
                    cols.append(out[k][:, None])
                    names.append(k)
    head = ("mean over %d boxes; *_std = scatter between boxes (error of the mean = std / sqrt(%d));\n"
            "B*_noshot = B - Poisson shot noise, subtracted box by box; (Mpc/h)^6; nbar %.6e (scatter %.2e)\n%s"
            % (n, n, out["nbar"], out["nbar_all"].std(ddof=1), "  ".join(names)))
    np.savetxt(a.out + ".txt", np.hstack(cols), fmt="%.8e", header=head)
    pe = out["pk_edges"]
    cols = [pe[:-1], pe[1:], out.get("pk_kmean", out.get("pk_kmean_real")), out["pk_nmodes"]]
    names = ["k_lo", "k_hi", "k_mean", "N_modes"]
    for t in ("", "_real"):
        for l in ELLS:
            if "P%d%s" % (l, t) in out:
                cols += [out["P%d%s" % (l, t)], out["P%d%s_std" % (l, t)]]
                names += ["P%d%s" % (l, t), "P%d%s_std" % (l, t)]
    head = ("power spectrum multipoles, mean over %d boxes and scatter between boxes, (Mpc/h)^3;\n"
            "shot noise 1/nbar = %.6e NOT subtracted\n%s" % (n, 1.0 / out["nbar"], "  ".join(names)))
    np.savetxt(a.out + "_pk.txt", np.column_stack(cols), fmt="%.8e", header=head)
    log("combined %d boxes -> %s.npz, .txt, _pk.txt" % (n, a.out))
    kc = out["kcen"]
    for t in tags:
        for l in ELLS:
            if "B%d%s" % (l, t) not in out:
                continue
            lim = 0.20 if l == 0 else 0.15
            sel = kc[:, 0] < lim + 1e-9
            snr = out["B%d_noshot%s" % (l, t)][sel] / (out["B%d_noshot%s_std" % (l, t)][sel] / np.sqrt(n))
            log("B%d%s - shot, %d bins with k1 < %.2f: median |mean / error of the mean| = %.1f; above 3 sigma: %d bins"
                % (l, t, sel.sum(), lim, np.median(np.abs(snr)), (np.abs(snr) > 3).sum()))
    if not a.no_plot:
        try:
            figure(a.out, out)
        except ImportError:
            log("matplotlib not available: no figure")


def figure(prefix, out):
    """B_l against the triangle index (sorted by k1, then k2, k3): mean over the boxes
    with the Poisson shot noise subtracted, its box-to-box scatter, and the raw mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid_c, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    tag = "" if "B0" in out else "_real"
    ells = [l for l in ELLS if "B%d%s" % (l, tag) in out]
    n = int(out["nphase"])
    kc = out["kcen"]
    order = np.lexsort((kc[:, 2], kc[:, 1], kc[:, 0]))
    kc = kc[order]
    idx = np.arange(len(kc))
    fig, axes = plt.subplots(len(ells), 1, figsize=(10, 2.2 + 2.3 * len(ells)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    kkk = kc.prod(axis=1)                       # k1 k2 k3 takes out most of the dynamic range
    for ax, l in zip(axes, ells):
        raw = out["B%d%s" % (l, tag)][order] * kkk * 1e-3
        sub = out["B%d_noshot%s" % (l, tag)][order] * kkk * 1e-3
        err = out["B%d_noshot%s_std" % (l, tag)][order] * kkk * 1e-3
        lim = 0.20 if l == 0 else 0.15
        beyond = np.nonzero(kc[:, 0] > lim + 1e-9)[0]
        if len(beyond):
            ax.axvspan(beyond[0] - 0.5, idx[-1] + 0.5, color="#f3f3f3", lw=0, zorder=0)
            ax.text(beyond[0] + 0.008 * len(idx), 0.04, r"$k_1 > %.2f$: not used for $\ell > 0$ in 2507.22110" % lim,
                    transform=ax.get_xaxis_transform(), fontsize=8, color=ink2, va="bottom")
        ax.fill_between(idx, sub - err, sub + err, color=blue, alpha=0.22, lw=0,
                        label="box-to-box scatter (one box)")
        ax.plot(idx, raw, color=orange, lw=1.0, label="as measured (shot noise included)")
        ax.plot(idx, sub, color=blue, lw=1.3, label="Poisson shot noise subtracted")
        ax.axhline(0, color=ink2, lw=0.6)
        ax.set_ylabel(r"$k_1 k_2 k_3\,B_%d$  $[10^{3}\,(h^{-1}{\rm Mpc})^3]$" % l, color=ink)
        ax.grid(color=grid_c, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors=ink2, labelsize=8)
        ax.set_xlim(-0.5, idx[-1] + 0.5)
        used = slice(0, beyond[0]) if len(beyond) else slice(None)       # scale to the range in use
        lo = float(min((sub - err)[used].min(), raw[used].min(), 0.0))
        hi = float(max((sub + err)[used].max(), raw[used].max(), 0.0))
        pad = 0.06 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - pad, hi + pad)
    # ticks where k1 changes, labelled with k1, thinned so that the labels do not touch
    starts = np.nonzero(np.diff(kc[:, 0], prepend=-1) > 1e-9)[0]
    ticks = []
    for i in starts[::-1]:
        if not ticks or ticks[-1] - i >= 0.055 * len(idx):
            ticks.append(i)
    ticks = ticks[::-1]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(["%.3f" % kc[i, 0] for i in ticks])
    axes[-1].set_xlabel(r"triangle bin, ordered by $k_1 \geq k_2 \geq k_3$; a tick marks the first bin with that $k_1$ "
                        r"[$h\,{\rm Mpc}^{-1}$]", color=ink)
    fig.suptitle("Bispectrum multipoles%s: mean of %d boxes, %d triangle bins, nbar = %.3g, line of sight %s"
                 % (" (real space)" if tag else "", n, len(kc), float(out["nbar"]), str(out["los"])),
                 fontsize=10.5, color=ink, x=0.01, ha="left", y=0.995)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.972), ncol=3, frameon=False,
               fontsize=8.5, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (prefix, ext), dpi=160)
    plt.close(fig)
    log("figure: %s.png, .pdf" % prefix)


# ----------------------------------------------------------------- self-test

def brute_force(dk, box, edges, big):
    """Direct sum over closed triangles of the modes of a small grid (all three
    multipoles, the triangle count and the mean Legendre weights)."""
    full = np.fft.fftn(np.fft.irfftn(dk, s=(big, big, big), axes=(0, 1, 2)))
    n1 = np.fft.fftfreq(big, 1.0 / big).astype(int)
    kf = 2 * np.pi / box
    nx, ny, nz = np.meshgrid(n1, n1, n1, indexing="ij")
    kmag = kf * np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    ib = np.searchsorted(edges, kmag, side="right") - 1
    ib[(kmag < edges[0]) | (kmag >= edges[-1])] = -1
    sel = np.argwhere(ib >= 0)
    vec = np.array([n1[sel[:, 0]], n1[sel[:, 1]], n1[sel[:, 2]]]).T
    bins = ib[ib >= 0]
    val = full[ib >= 0]
    mu = vec[:, 2] / np.sqrt((vec ** 2).sum(1))
    lookup = {tuple(v): i for i, v in enumerate(vec)}
    nb = len(edges) - 1
    acc = {}
    for i in range(len(vec)):
        for j in range(len(vec)):
            q = (-vec[i, 0] - vec[j, 0], -vec[i, 1] - vec[j, 1], -vec[i, 2] - vec[j, 2])
            m = lookup.get(q)
            if m is None:
                continue
            a, b, c = bins[i], bins[j], bins[m]
            if not a <= b <= c:
                continue
            e = acc.setdefault((c, b, a), np.zeros(1 + 2 * len(ELLS), dtype=complex))
            e[0] += 1
            for t, l in enumerate(ELLS):
                L = legendre(l, mu[m])
                e[1 + t] += val[i] * val[j] * val[m] * L
                e[1 + len(ELLS) + t] += L
    return acc, nb


def selftest(a):
    rng = np.random.default_rng(12345)
    fails = []

    def verdict(name, value, limit):
        good = value < limit
        print("%s  %-74s %.2e (limit %.0e)" % ("ok  " if good else "FAIL", name, value, limit), flush=True)
        if not good:
            fails.append(name)

    # 1. FFT sums = brute-force sums over closed triangles
    box, big = 100.0, 20
    kf = 2 * np.pi / box
    edges = kf * np.array([1.2, 2.6, 3.9, 5.3, 6.4])                 # top edge < big/3 * k_f
    field = rng.standard_normal((big, big, big))
    field = field + 0.4 * field ** 2 + 0.3 * np.roll(field, 1, axis=2) ** 3   # non-Gaussian, anisotropic
    dk = np.fft.rfftn(field) / big ** 3
    dk[0, 0, 0] = 0
    m = int(np.floor(edges[-1] / kf))
    dk = lowk(dk, big, m, big)
    res = bispectrum(dk, box, edges, 1, None, verbose=False)
    acc, _ = brute_force(dk, box, edges, big)
    vol = box ** 3
    worst = {"count": 0.0, "B": 0.0, "L": 0.0}
    seen = 0
    for i, t in enumerate(map(tuple, res["tri"])):
        e = acc.get(t)
        if e is None:
            fails.append("triangle bin %s has no triangles in the brute-force sum" % (t,))
            continue
        seen += 1
        worst["count"] = max(worst["count"], abs(res["ntri"][i] / e[0].real - 1))
        for j, l in enumerate(ELLS):
            ref = (2 * l + 1) * vol ** 2 * e[1 + j].real / e[0].real
            scale = (2 * l + 1) * vol ** 2 * np.abs(dk).max() ** 3
            worst["B"] = max(worst["B"], abs(res["B%d" % l][i] - ref) / scale)
            worst["L"] = max(worst["L"], abs(res["lmean%d" % l][i] - (2 * l + 1) * e[1 + len(ELLS) + j].real / e[0].real))
    print("test 1: FFT estimator against a direct sum over triangles (%d triangle bins, %d-cube)"
          % (seen, big))
    verdict("triangle counts", worst["count"], 1e-9)
    verdict("B0, B2, B4 (relative to the largest product)", worst["B"], 1e-9)
    verdict("mean Legendre weights", worst["L"], 1e-9)
    closed = [t for t in acc if 0.5 * (edges[t[0]] + edges[t[0] + 1]) <=
              0.5 * (edges[t[1]] + edges[t[1] + 1]) + 0.5 * (edges[t[2]] + edges[t[2] + 1]) + 1e-12]
    verdict("triangle-bin list: missing or extra bins", float(len(set(closed) ^ set(map(tuple, res["tri"])))), 0.5)

    # 2. painting: modes of the density grid = exact Fourier sums over the points
    box, nmesh, npts = 500.0, 64, 20000
    pos = rng.uniform(0, box, (npts, 3))
    pos[: npts // 2, 2] = np.mod(pos[: npts // 2, 2] + 30 * np.sin(2 * np.pi * 3 * pos[: npts // 2, 0] / box), box)
    kf = 2 * np.pi / box
    m = nmesh // 8                                                    # up to a quarter of the Nyquist frequency
    dkp = density_modes(pos, box, nmesh, m, 2 * m + 2, 1, True)
    dkn = density_modes(pos, box, nmesh, m, 2 * m + 2, 1, False)
    modes = [(3, 0, 0), (1, -2, 3), (-5, 4, 2), (m, m, m), (-m, 0, m), (0, -7, 1), (2, 2, 0), (-m, -m, m)]
    err_i = err_n = 0.0
    for q in modes:
        exact = np.exp(-1j * kf * (pos @ np.array(q, dtype=float))).sum() / npts
        ix = (q[0] % (2 * m + 2), q[1] % (2 * m + 2), q[2])
        err_i = max(err_i, abs(dkp[ix] - exact))
        err_n = max(err_n, abs(dkn[ix] - exact))
    rms = 1 / np.sqrt(npts)
    print("test 2: painted modes against exact Fourier sums (8 modes up to k_Nyq/4; in units of the rms mode)")
    verdict("CIC + interlacing", err_i / rms, 5e-2)
    verdict("interlacing error / error without it", err_i / err_n, 1.0)

    # 3. Poisson points: B0 = 1/nbar^2, B2 = 0, B4 = <L4>/nbar^2 (the mean of L4 over
    #    the triangles of a cubic grid is not zero), and B - B_shot = 0 for every multipole.
    #    Averages over the triangle bins, weighted by the number of triangles.
    box, nmesh, npts, nreal = 1000.0, 96, 20000, 48
    edges = k_edges(0.02, 0.10, 0.02)
    mb, bigb = grid_for(edges[-1], box)
    nbar = npts / box ** 3
    rows = []
    for _ in range(nreal):
        d = density_modes(rng.uniform(0, box, (npts, 3)), box, nmesh, mb, bigb, a.workers, True)
        r = bispectrum(d, box, edges, a.workers, nbar, verbose=False)
        w = r["ntri"] / r["ntri"].sum()
        rows.append([(w * r["B%d" % l]).sum() * nbar ** 2 for l in ELLS]
                    + [(w * (r["B%d" % l] - r["B%d_shot" % l])).sum() * nbar ** 2 for l in ELLS])
    rows = np.array(rows)
    mean, err = rows.mean(0), rows.std(0, ddof=1) / np.sqrt(nreal)
    expect = [1.0, float((w * r["lmean2"]).sum()), float((w * r["lmean4"]).sum()), 0.0, 0.0, 0.0]
    names = ["B0", "B2", "B4", "B0 - Poisson shot noise", "B2 - Poisson shot noise", "B4 - Poisson shot noise"]
    print("test 3: %d Poisson samples of %d points, %d triangle bins (units of 1/nbar^2)"
          % (nreal, npts, len(r["tri"])))
    for name, m_, e_, x_ in zip(names, mean, err, expect):
        verdict("%-24s %+.4f +- %.4f, expected %+.4f: difference" % (name, m_, e_, x_), abs(m_ - x_), 0.05)
    verdict("largest statistical error of these six means", float(err.max()), 0.02)

    # 4. rotating the box: line of sight x on the catalog = line of sight z on the rotated one
    kcat = rng.uniform(-0.5 * box, 0.5 * box, (npts, 3))
    vel = 300 * rng.standard_normal((npts, 3))
    cat = np.zeros(npts, dtype=[(c, "f8") for c in ("x", "y", "z", "z_rsd", "vx", "vy", "vz")])
    for i, c in enumerate("xyz"):
        cat[c] = kcat[:, i]
        cat["v" + c] = vel[:, i]
    cat["z_rsd"] = cat["z"] + 0.011343 * cat["vz"]
    cat["z_rsd"][cat["z_rsd"] > 0.5 * box] -= box
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "cat.npy")
        np.save(f, cat)
        px, _, info = read_catalog(f, box, "x", "rsd")
        rot = np.zeros(npts, dtype=cat.dtype)
        for src, dst in (("y", "x"), ("z", "y"), ("x", "z")):
            rot[dst] = cat[src]
            rot["v" + dst] = cat["v" + src]
        rot["z_rsd"] = rot["z"] + 0.011343 * rot["vz"]
        np.save(f, rot)
        pz, _, _ = read_catalog(f, box, "z", "rsd")
    print("test 4: catalog reader")
    diff = px - pz
    diff -= box * np.round(diff / box)
    verdict("line of sight x = z of the rotated catalog (Mpc/h)", float(np.abs(diff).max()), 1e-9)
    verdict("velocity factor recovered (Mpc/h per km/s)", abs(info["s_fit"] - 0.011343), 1e-9)

    # 5. PolyBin3D, the public code of the papers' authors, when it is installed
    try:
        import PolyBin3D as pb
    except ImportError:
        print("test 5: PolyBin3D not installed here: comparison skipped")
        pb = None
    if pb is not None:
        worst = polybin_compare(pb, rng)
        print("test 5: PolyBin3D BSpec.Bk_ideal(discreteness_correction=False), global line of sight")
        verdict("B0, B2, B4: largest relative difference", worst, 1e-8)

    if fails:
        print("SELF-TEST FAILED: %d check(s)" % len(fails))
        return 1
    print("SELF-TEST PASSED")
    return 0


def polybin_compare(pb, rng, big=48, box=600.0):
    """Largest relative difference with PolyBin3D on one non-Gaussian, anisotropic grid."""
    kf = 2 * np.pi / box
    edges = kf * np.array([1.5, 3.2, 4.9, 6.6, 8.3, 10.0, 11.7])
    g = rng.standard_normal((big, big, big))
    gk = np.fft.rfftn(g)
    kmag, mu, _ = kspace(big, box)
    gk *= np.exp(-(kmag / (6 * kf)) ** 2) * (1 + 0.8 * mu ** 2)
    g = np.fft.irfftn(gk, s=(big, big, big), axes=(0, 1, 2))
    g = g / g.std()
    field = g + 0.5 * (g ** 2 - 1.0)
    field -= field.mean()
    kw = dict(boxcenter=[0, 0, 0], pixel_window="none", nthreads=1, sightline="global")
    try:
        base = pb.PolyBin3D([box] * 3, [big] * 3, backend="fftw", **kw)
    except Exception:                                                # no pyfftw: let PolyBin3D choose
        base = pb.PolyBin3D([box] * 3, [big] * 3, **kw)
    bs = pb.BSpec(base, edges, lmax=4)
    ref = bs.Bk_ideal(field, discreteness_correction=False)
    dk = np.fft.rfftn(field) / big ** 3
    dk[0, 0, 0] = 0
    dk = lowk(dk, big, int(np.floor(edges[-1] / kf)), big)
    res = bispectrum(dk, box, edges, 1, None, verbose=False)
    worst = 0.0
    for l in ELLS:
        theirs = np.asarray(ref["b%d" % l], dtype=float)
        if len(theirs) != len(res["B%d" % l]):
            return np.inf
        worst = max(worst, float(np.abs(res["B%d" % l] / theirs - 1).max()))
    return worst


# ----------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="run the checks of the estimator and exit")
    p.add_argument("--combine", nargs="+", metavar="PATH", help="mean and scatter of bk_*.npz results")
    p.add_argument("--match", default="", help="--combine: only files whose name contains this")
    p.add_argument("--no-plot", action="store_true", help="--combine: no figure")
    p.add_argument("--catalog", help="catalog .npy")
    p.add_argument("--out", help="output prefix")
    p.add_argument("--box", type=float, default=None,
                   help="box side in Mpc/h (default: box_size of the HDF5 next to catalogs/, else 2000)")
    p.add_argument("--los", choices=("x", "y", "z"), default="z", help="line of sight (default z: stored z_rsd)")
    p.add_argument("--space", choices=("rsd", "real", "both"), default="rsd")
    p.add_argument("--nmesh", type=int, default=512, help="cells per side of the density grid")
    p.add_argument("--no-interlace", action="store_true")
    p.add_argument("--kmin", type=float, default=0.01)
    p.add_argument("--kmax", type=float, default=0.20)
    p.add_argument("--dk", type=float, default=0.01)
    p.add_argument("--dk-p", type=float, default=0.01, help="bin width of the power-spectrum multipoles")
    p.add_argument("--kmax-p", type=float, default=0.40, help="largest k of the power-spectrum multipoles")
    p.add_argument("--check-lrgs", nargs="+", metavar="FILE",
                   help="lrgs.py result files (real and/or RSD) of the same catalog: compare the power spectra")
    p.add_argument("--check-nmu", type=int, default=3, help="mu bins of the lrgs.py RSD results")
    p.add_argument("--check-tol", type=float, default=0.02, help="largest allowed |P ratio - 1| per bin")
    p.add_argument("--check-fatal", action="store_true",
                   help="when --check-lrgs does not match: write no result and exit 1")
    p.add_argument("--workers", type=int, default=max(1, min(32, len(os.sched_getaffinity(0)))
                                                     if hasattr(os, "sched_getaffinity") else 4),
                   help="FFT threads")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.selftest:
        sys.exit(selftest(a))
    if a.combine:
        if not a.out:
            sys.exit("--combine needs --out")
        sys.exit(combine(a) or 0)
    if not (a.catalog and a.out):
        p.error("give --catalog and --out (or --selftest, or --combine)")
    sys.exit(measure(a))


if __name__ == "__main__":
    main()
