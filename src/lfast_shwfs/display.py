"""Quick-look images and the standalone live page. Plotting never runs inside
the core pipeline; the watcher calls this after the result files are written.

Every panel is drawn with origin='lower' (detector column to the right, row
up), the same orientation as the pupil frame in the result conventions.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _binned(frame, f=4):
    a = np.asarray(frame, np.float32)
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).max(axis=(1, 3))


def _lim(a) -> float:
    a = np.asarray(a, float)
    v = np.nanpercentile(np.abs(a), 99) if np.isfinite(a).any() else 1.0
    return float(v) if np.isfinite(v) and v > 0 else 1.0


def quicklook(result, arrays, frame, cal, path, title: str = "") -> Path:
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.5))
    ok = result.ok
    fig.patch.set_facecolor("white" if ok else "#fde8e8")
    banner = "OK" if ok else "FLAGGED: " + ", ".join(result.flags)
    fig.suptitle(f"{title}\n{banner}", color="black" if ok else "#b00020", fontsize=11)

    # (a) SHWFS frame with the usable lenslets and their spot shifts (x20)
    ax = axs[0, 0]
    f = 4
    img = _binned(frame, f)
    lo, hi = np.percentile(img, [1, 99.8])
    ax.imshow(np.sqrt(np.clip(img - lo, 0, None)), origin="lower", cmap="gray",
              extent=(0, img.shape[1] * f, 0, img.shape[0] * f), vmax=np.sqrt(max(hi - lo, 1)))
    v = arrays["valid"]
    ref = cal.reference
    ax.scatter(ref[~v, 0], ref[~v, 1], s=6, c="#e66101", marker="x", lw=0.8, label="dropped")
    ax.quiver(ref[v, 0], ref[v, 1],
              (arrays["d1"][v, None] * cal.axes[0] + arrays["d2"][v, None] * cal.axes[1])[:, 0],
              (arrays["d1"][v, None] * cal.axes[0] + arrays["d2"][v, None] * cal.axes[1])[:, 1],
              color="#1b9e77", angles="xy", scale_units="xy", scale=1 / 20, width=0.002)
    ax.set_title(f"SHWFS frame, spot shifts x20 ({result.n_lenslets_used}/{result.n_lenslets_calibrated} lenslets)",
                 fontsize=9)
    ax.set_xlabel("detector x (column)")
    ax.set_ylabel("detector y (row)")

    # (b) modal map
    ax = axs[0, 1]
    m = arrays.get("modal_map_no_tt_nm", arrays["modal_map_nm"])
    lim = _lim(m)
    im = ax.imshow(m, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(-1, 1, -1, 1))
    fig.colorbar(im, ax=ax, label="nm (wavefront)")
    ax.set_title(f"modal wavefront, tip/tilt removed: rms {result.rms_nm['minus_piston_tip_tilt']:.0f} nm; "
                 f"{result.rms_nm['minus_piston_tip_tilt_defocus']:.0f} nm without defocus", fontsize=9)
    ax.set_xlabel("pupil axis 1")
    ax.set_ylabel("pupil axis 2")

    # (c) zonal phase per lenslet
    ax = axs[1, 0]
    idx = np.asarray(arrays["indices"])
    ph = np.asarray(arrays["zonal_phase_nm"], float)
    xy = arrays.get("pupil_xy", (idx - cal.pupil_centre) / cal.pupil_radius)
    ok_ = np.isfinite(ph)
    if ok_.sum() > 3:
        A = np.column_stack([np.ones(ok_.sum()), xy[ok_, 0], xy[ok_, 1]])
        sol, *_ = np.linalg.lstsq(A, ph[ok_], rcond=None)
        ph = ph - (sol[0] + sol[1] * xy[:, 0] + sol[2] * xy[:, 1])
    lim = _lim(ph)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=ph, cmap="RdBu_r", vmin=-lim, vmax=lim, s=55, marker="s")
    fig.colorbar(sc, ax=ax, label="nm (wavefront)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"zonal (Southwell) phase, tip/tilt removed: rms "
                 f"{result.rms_nm['zonal_minus_piston_tip_tilt']:.0f} nm", fontsize=9)

    # (d) Zernike coefficients, Noll 4 and up (tip/tilt are mostly pointing and seeing)
    ax = axs[1, 1]
    j = np.array(result.noll)
    c = np.array(result.coeffs_nm)
    e = np.array(result.coeffs_frame_std_nm) / np.sqrt(max(result.n_frames, 1))
    sel = j >= 4
    ax.bar(j[sel], c[sel], yerr=e[sel] if result.n_frames > 1 else None, color="#386cb0", capsize=1.5)
    ax.axhline(0, color="k", lw=0.6)
    for jj in (4, 5, 6, 7, 8, 11):
        if jj in result.noll:
            ax.annotate(f"{result.coeff(jj):.0f}", (jj, result.coeff(jj)), fontsize=7, ha="center",
                        va="bottom" if result.coeff(jj) >= 0 else "top")
    ax.set_xlabel("Noll index (4 defocus, 5-6 astig, 7-8 coma, 11 spherical)")
    ax.set_ylabel("nm (wavefront)")
    ax.set_title(f"Zernike coefficients ({result.n_frames} frames; tip {result.coeff(2):.0f}, "
                 f"tilt {result.coeff(3):.0f} nm)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


TREND_MODES = {4: "defocus", 5: "astig 45", 6: "astig 0", 7: "coma y", 8: "coma x", 11: "spherical"}


def trend(rows, path) -> Path | None:
    if not rows:
        return None
    plt = _plt()
    t = [_dt.datetime.fromisoformat(r["created_utc"]) for r in rows]
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    for j, name in TREND_MODES.items():
        axs[0].plot(t, [r["coeffs_nm"][r["noll"].index(j)] for r in rows], ".-", label=name, ms=3)
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].legend(fontsize=7, ncol=3)
    axs[0].set_ylabel("nm")
    axs[1].plot(t, [r["rms_nm"]["minus_piston_tip_tilt"] for r in rows], ".-", label="rms without tip/tilt")
    axs[1].plot(t, [r["rms_nm"]["minus_piston_tip_tilt_defocus"] for r in rows], ".-", label="... and defocus")
    bad = [i for i, r in enumerate(rows) if not r["ok"]]
    if bad:
        axs[1].plot([t[i] for i in bad], [rows[i]["rms_nm"]["minus_piston_tip_tilt"] for i in bad], "rx",
                    label="flagged")
    axs[1].legend(fontsize=7)
    axs[1].set_ylabel("nm")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return Path(path)


def live_page(live_dir, quicklook_png, result, rows, refresh_s: int = 3) -> Path:
    """Write live/index.html (auto-refreshing), live/latest.png and live/trend.png."""
    live = Path(live_dir)
    live.mkdir(parents=True, exist_ok=True)
    latest = live / "latest.png"
    tmp = live / "latest.png.tmp"
    tmp.write_bytes(Path(quicklook_png).read_bytes())
    tmp.replace(latest)
    trend(rows[-500:], live / "trend.png")
    status = "OK" if result.ok else "FLAGGED: " + ", ".join(result.flags)
    color = "#1b7f3b" if result.ok else "#b00020"
    rowsel = [(j, n, c, s) for j, n, c, s in zip(result.noll, result.mode_names, result.coeffs_nm,
                                                  result.coeffs_frame_std_nm) if j <= 15]
    table = "".join(f"<tr><td>{j}</td><td>{html.escape(n)}</td><td>{c:.0f}</td><td>{s:.0f}</td></tr>"
                    for j, n, c, s in rowsel)
    src = html.escape(result.source[0].rsplit("/", 2)[-2] if result.source else "")
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{refresh_s}"><title>SHWFS live</title>
<style>body{{font-family:sans-serif;margin:12px;background:#fff;color:#111}}
.s{{font-size:20px;font-weight:bold;color:{color}}} td,th{{padding:2px 8px;text-align:right}}
img{{max-width:100%}}</style></head><body>
<div class="s">{html.escape(status)}</div>
<div>{html.escape(result.created_utc)} &middot; series {src} &middot; {result.n_frames} frames &middot;
{result.n_lenslets_used}/{result.n_lenslets_calibrated} lenslets &middot; calibration {result.cal_id}
({html.escape(result.zero_point)}) &middot; rms without tip/tilt {result.rms_nm['minus_piston_tip_tilt']:.0f} nm</div>
<img src="latest.png?{len(rows)}"><img src="trend.png?{len(rows)}">
<table><tr><th>Noll</th><th>mode</th><th>nm</th><th>frame std</th></tr>{table}</table>
<p>nm of wavefront; pupil axes are SHWFS detector axes, not yet registered to the mirror.</p>
</body></html>"""
    tmp = live / "index.html.tmp"
    tmp.write_text(page)
    tmp.replace(live / "index.html")
    return live / "index.html"


def read_rows(jsonl) -> list[dict]:
    p = Path(jsonl)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
