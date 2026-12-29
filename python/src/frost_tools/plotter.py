"""The diagnostic plot of a candidate, and pages of them."""

from __future__ import annotations

import base64
import html
import io
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

from frost_tools.analytics import (
    CLIP_PERCENTILES,
    Diagnostics,
    clip_limits,
    describe,
    diagnose,
)
from frost_tools.schema import Cutout

MARKER = "#ff6f52"
NO_EDGES = "Row (file has no band edges)"
NO_DATA = "#5a5a5a"  # pixels frost left at exactly 0
_LIGHT = {
    "surface": "#ffffff",
    "ink": "#191919",
    "muted": "#666666",
    "faint": "#d9d9d9",
    "pulse": "#257de0",
    "dm": "#ec4647",
    "mask": "#ec4647",
    "warn": "#b34700",
}
_DARK = {
    "surface": "#191919",
    "ink": "#efefef",
    "muted": "#9c9c9c",
    "faint": "#444444",
    "pulse": "#338ced",
    "dm": "#eb6263",
    "mask": "#eb6263",
    "warn": "#f2a600",
}
# matplotlib's settings are global: one plot at a time in a process.
_lock = threading.Lock()


@dataclass
class Style:
    cmap: str = "inferno"
    dark: bool = False
    dpi: int = 120
    percentiles: tuple[float, float] = CLIP_PERCENTILES
    sigma: tuple[float, float] | None = None


def warnings_of(cut: Cutout) -> list[str]:
    """What to know before trusting the DM axis."""
    bits = int(cut.meta.get("dmt_extrapolated", 0))
    out = []
    if bits & 1:
        out.append("DM axis below 0")
    if bits & 2:
        out.append("DM axis beyond search")
    if cut.coarse_dmt:
        out.append("coarse DM-time bin")
    return out


def _finite_limits(*series, pad=0.08) -> tuple[float, float]:
    values = np.concatenate([np.ravel(s) for s in series])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0
    low, high = float(values.min()), float(values.max())
    margin = pad * (high - low) or 1.0
    return low - margin, high + margin


class _Plot:
    def __init__(self, cut, diag, style, scores, label):
        self.cut, self.diag, self.style = cut, diag, style
        self.scores, self.label = scores or {}, label
        self.colour = _DARK if style.dark else _LIGHT
        self.fig = Figure(
            figsize=(16, 10), dpi=style.dpi, facecolor=self.colour["surface"]
        )
        FigureCanvasAgg(self.fig)

    # -- axes --------------------------------------------------------------

    def axes(self, left, bottom, width, height, **share):
        ax = self.fig.add_axes((left, bottom, width, height), **share)
        c = self.colour
        ax.set_facecolor(c["surface"])
        for spine in ax.spines.values():
            spine.set_color(c["muted"])
            spine.set_linewidth(0.8)
        ax.tick_params(colors=c["ink"], labelsize=9, width=0.8, length=3)
        ax.xaxis.label.set_color(c["ink"])
        ax.yaxis.label.set_color(c["ink"])
        return ax

    def time_extent(self, tsamp, first=0, last=None):
        """Edges of the bins [first, last) in ms from the pulse."""
        last = self.cut.ft.shape[0] if last is None else last
        middle = self.cut.time_bin + 0.5
        return (first - middle) * tsamp * 1e3, (last - middle) * tsamp * 1e3

    def image(self, ax, image, extent, origin):
        low, high = clip_limits(
            image, self.style.percentiles, self.style.sigma
        )
        cmap = matplotlib.colormaps[self.style.cmap].with_extremes(bad=NO_DATA)
        ax.imshow(
            np.ma.masked_equal(image, 0.0),
            origin=origin,
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=low,
            vmax=high,
        )

    def title(self, ax, name):
        ax.set_title(
            name, loc="left", fontsize=10, color=self.colour["ink"], pad=4
        )

    def mask_strip(self, box, mask, band, name="masked"):
        ax = self.axes(*box)
        c = self.colour
        ramp = np.linspace(0.0, 1.0, 64)[:, None]
        base = np.array(matplotlib.colors.to_rgb(c["surface"]))
        full = np.array(matplotlib.colors.to_rgb(c["mask"]))
        ax.imshow(
            mask[:, None],
            origin="upper",
            extent=(0, 1, *band),
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(base + (ramp * (full - base))),
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(name, fontsize=8, color=c["muted"])

    # -- panels ------------------------------------------------------------

    def banner(self):
        cut, c = self.cut, self.colour
        self.fig.text(
            0.045,
            0.972,
            cut.cand_id,
            fontsize=13,
            weight="bold",
            color=c["ink"],
            va="center",
        )
        raw = str(cut.beam.get("rawdatafile") or "")
        parts = [re.split(r"[\\/]", raw)[-1]] if raw else []
        beam, nbeams = cut.meta.get("beam_id"), cut.attrs.get("nbeams")
        if beam is not None and beam == beam:
            of = f"/{int(nbeams)}" if nbeams is not None else ""
            parts.append(f"beam {int(beam)}{of}")
        self.fig.text(
            0.045,
            0.948,
            "   |   ".join(parts),
            fontsize=10,
            color=c["muted"],
            va="center",
        )
        badges = []
        if self.label:
            badges.append((self.label.upper(), c["ink"]))
        if self.scores:
            votes = f"{self.scores['votes']}/{len(self.scores['probs'])}"
            badges.append(
                (f"FETCH p={self.scores['prob']:.2f}  {votes}", c["pulse"])
            )
        badges += [(f"! {w}", c["warn"]) for w in warnings_of(cut)]
        right = 0.985
        for name, colour in reversed(badges):
            item = self.fig.text(
                right,
                0.948,
                name,
                fontsize=10,
                color=c["ink"],
                ha="right",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "none",
                    "edgecolor": colour,
                },
            )
            box = item.get_window_extent(self.fig.canvas.get_renderer())
            right -= (box.width / self.fig.bbox.width) + 0.012

    def table(self):
        lines = describe(self.cut, self.scores)
        step = min(0.0205, 0.425 / max(len(lines), 1))
        for i, (name, value) in enumerate(lines):
            y = 0.905 - (i * step)
            common = {"fontsize": 9.5, "family": "monospace", "va": "center"}
            self.fig.text(0.045, y, name, color=self.colour["muted"], **common)
            self.fig.text(0.115, y, value, color=self.colour["ink"], **common)

    def context(self):
        """The whole band. Without a plane of its own it is the candidate's."""
        cut = self.cut
        plane, band, mask = (
            (cut.ft, cut.band, cut.mask)
            if cut.full is None
            else (cut.full, cut.full_band, cut.mask_full)
        )
        ax = self.axes(0.045, 0.07, 0.262, 0.36)
        extent = (*self.time_extent(cut.tsamp_ft), *(band or (256, 0)))
        self.image(ax, plane.T, extent, "upper")
        ax.set_xlabel("Time from pulse (ms)")
        if band is None:
            self.title(ax, "Full band")
            ax.set_ylabel(NO_EDGES)
        else:
            self.title(ax, "Full band  (bar: band shown on the right)")
            ax.set_ylabel("Frequency (MHz)")
            self.mark_band(ax, band)
        if mask is not None:
            self.mask_strip((0.322, 0.07, 0.012, 0.36), mask, band)

    def mark_band(self, ax, whole):
        """A bar on the right edge along the band of the other panels."""
        cut = self.cut
        at = blended_transform_factory(ax.transAxes, ax.transData)
        low, high = cut.band
        ax.add_patch(
            Rectangle(
                (1.008, low),
                0.022,
                high - low,
                transform=at,
                color=MARKER,
                lw=0,
                clip_on=False,
            )
        )
        wide = [cut.meta.get(k, math.nan) for k in ("f_low", "f_high")]
        tol = 1e-3 * (whole[1] - whole[0])
        for edge, own in zip(wide, cut.band, strict=True):
            if math.isfinite(edge) and abs(edge - own) > tol:
                ax.axhline(edge, color=MARKER, ls=":", lw=1.2)

    def pulse(self):
        cut, diag, c = self.cut, self.diag, self.colour
        main, side = (0.395, 0.405), (0.815, 0.165)
        prof = self.axes(main[0], 0.80, main[1], 0.115)
        ft = self.axes(main[0], 0.455, main[1], 0.335, sharex=prof)
        spec = self.axes(side[0], 0.455, side[1], 0.335, sharey=ft)

        extent = (*self.time_extent(cut.tsamp_ft), *cut.band)
        self.image(ft, cut.ft.T, extent, "upper")
        ft.set_ylabel("Frequency (MHz)")

        times = np.arange(cut.ft.shape[0]) - cut.time_bin
        times = times * cut.tsamp_ft * 1e3
        half = (diag.half_bins + 0.5) * cut.tsamp_ft * 1e3
        prof.axvspan(-half, half, color=c["pulse"], alpha=0.15, lw=0)
        if diag.zerodm is not None:
            prof.step(
                times,
                diag.zerodm,
                where="mid",
                color=c["muted"],
                lw=0.8,
                alpha=0.6,
                label="DM = 0",
            )
        prof.step(
            times,
            diag.profile,
            where="mid",
            color=c["pulse"],
            lw=1.2,
            label="dedispersed",
        )
        if diag.zerodm is not None:
            prof.legend(
                loc="upper right",
                fontsize=8,
                frameon=False,
                labelcolor=c["ink"],
            )
        prof.set_ylabel("S/N per bin")
        prof.tick_params(labelbottom=False)
        prof.set_xlim(*extent[:2])

        rows = np.linspace(cut.band[1], cut.band[0], (2 * len(cut.ft[0])) + 1)
        rows = rows[1::2]  # row centres, top of the band first
        off, sigma = diag.spectrum_off, diag.spectrum_sigma
        spec.fill_betweenx(
            rows,
            off - sigma,
            off + sigma,
            color=c["faint"],
            lw=0,
            label="off pulse",
        )
        spec.plot(
            diag.spectrum_on, rows, color=c["pulse"], lw=1.0, label="on pulse"
        )
        spec.set_xlim(
            *_finite_limits(diag.spectrum_on, off - sigma, off + sigma)
        )
        if cut.mask is not None:
            at = blended_transform_factory(spec.transAxes, spec.transData)
            masked = rows[cut.mask > 0.5]
            spec.plot(
                np.full(masked.shape, 0.985),
                masked,
                transform=at,
                ls="",
                marker="_",
                ms=7,
                mew=1.2,
                color=c["mask"],
                label="masked",
            )
        spec.set_ylim(*cut.band)
        spec.tick_params(labelleft=False)
        spec.set_xlabel("S/N", labelpad=1)
        spec.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            fontsize=9,
            frameon=False,
            labelcolor=c["ink"],
            borderaxespad=0.0,
        )
        return ft

    def dm_time(self, ft):
        cut, diag, c = self.cut, self.diag, self.colour
        shared = {} if cut.coarse_dmt else {"sharex": ft}
        dmt = self.axes(0.395, 0.07, 0.405, 0.325, **shared)
        dmc = self.axes(0.815, 0.07, 0.165, 0.325, sharey=dmt)
        dms = cut.dms()
        half_row = 0.5 * float(dms[1] - dms[0]) or 0.5
        dm_low, dm_high = float(dms[0]) - half_row, float(dms[-1]) + half_row
        extent = (*self.time_extent(cut.tsamp_dmt), dm_low, dm_high)
        self.image(dmt, cut.dmt, extent, "lower")
        dmt.set_xlim(*extent[:2])
        dmt.set_ylim(dm_low, dm_high)
        dmt.set_ylabel("DM (pc/cc)")
        note = ""
        if cut.coarse_dmt:
            note = f" (coarse dt: {cut.tsamp_dmt * 1e3:.3f} ms)"
        dmt.set_xlabel("Time from pulse (ms)" + note)
        if not cut.coarse_dmt:
            ft.tick_params(labelbottom=False)

        # Ticks around the candidate, not over it.
        lowest = matplotlib.colormaps[self.style.cmap](0)[:3]
        tick = "#191919" if sum(lowest) > 1.5 else "#ffffff"
        style = {"color": tick, "lw": 1.4, "alpha": 0.9}
        at_x = blended_transform_factory(dmt.transData, dmt.transAxes)
        at_y = blended_transform_factory(dmt.transAxes, dmt.transData)
        for lo, hi in ((0.0, 0.05), (0.95, 1.0)):
            dmt.plot([0, 0], [lo, hi], transform=at_x, **style)
            dmt.plot([lo, hi], [cut.dm, cut.dm], transform=at_y, **style)
        if dm_low < 0.0 < dm_high and dms[0] < 0.0:
            dmt.axhline(0.0, color=tick, ls="--", lw=1.0, alpha=0.7)

        dmc.plot(diag.dm_curve, dms, color=c["dm"], lw=1.2, label="measured")
        dmc.plot(
            diag.dm_theory,
            dms,
            color=c["ink"],
            lw=1.2,
            ls="--",
            label="dispersed pulse",
        )
        dmc.set_xlim(*_finite_limits(diag.dm_curve, diag.dm_theory))
        dmc.xaxis.set_major_locator(MaxNLocator(4))
        dmc.tick_params(labelleft=False)
        dmc.set_xlabel("S/N")
        dmc.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            fontsize=8.5,
            frameon=False,
            labelcolor=c["ink"],
            borderaxespad=0.0,
            ncol=2,
            handlelength=1.6,
            columnspacing=1.0,
        )

    def draw(self) -> Figure:
        self.banner()
        self.table()
        self.context()
        self.dm_time(self.pulse())
        return self.fig


def render(
    cut: Cutout,
    style: Style | None = None,
    scores: dict | None = None,
    label: str = "",
    diagnostics: Diagnostics | None = None,
) -> Figure:
    """The diagnostic plot, as a figure that pyplot does not know of."""
    diagnostics = diagnostics or diagnose(cut)
    return _Plot(cut, diagnostics, style or Style(), scores, label).draw()


def save_plot(
    cut: Cutout,
    path,
    style: Style | None = None,
    scores: dict | None = None,
    label: str = "",
    thumbnail: bool = False,
) -> bytes | None:
    """Write the plot to `path`. Returns a small JPEG of it if asked."""
    style = style or Style()
    path = Path(path)
    with _lock, matplotlib.rc_context({"font.family": "DejaVu Sans"}):
        fig = render(cut, style, scores, label)
        try:
            options = {}
            if path.suffix.lower() == ".png":
                options["pil_kwargs"] = {"compress_level": 3}
            fig.savefig(
                path, dpi=style.dpi, facecolor=fig.get_facecolor(), **options
            )
            return _thumbnail(fig) if thumbnail else None
        finally:
            fig.clear()


def _thumbnail(fig: Figure, width: int = 480) -> bytes:
    from PIL import Image  # comes with matplotlib

    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    image = Image.fromarray(np.ascontiguousarray(pixels))
    image.thumbnail((width, width))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=80)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Gallery

_GALLERY = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>frost candidates</title>
<style>
:root{color-scheme:light dark}
body{font:14px system-ui,sans-serif;margin:16px}
header{position:sticky;top:0;background:Canvas;padding:8px 0;z-index:1}
#grid{display:grid;gap:12px;
 grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}
figure{margin:0}img{width:100%;display:block}
figcaption{font-size:12px;padding:4px 0}
</style></head><body>
<header>__COUNT__ candidates, sorted by
<select id="key"></select>
<button id="order" type="button">descending</button></header>
<div id="grid"></div>
<script>
const items=__ITEMS__;
const names={snr:"S/N",prob:"FETCH probability",dm:"DM",beam:"beam"};
const key=document.getElementById("key");
const order=document.getElementById("order");
for(const k in names)
 if(items.some(i=>i[k]!==null))key.add(new Option(names[k],k));
let down=true;
function show(v,d){return v===null?"-":v.toFixed(d)}
function draw(){
 const k=key.value,s=down?-1:1;
 items.sort((a,b)=>(a[k]===null)-(b[k]===null)||s*(a[k]-b[k]));
 document.getElementById("grid").replaceChildren(...items.map(i=>{
  const f=document.createElement("figure"),a=document.createElement("a"),
   m=document.createElement("img"),c=document.createElement("figcaption");
  a.href=i.href;m.src="data:image/jpeg;base64,"+i.thumb;m.alt=i.name;
  m.loading="lazy";a.append(m);
  c.textContent=`S/N ${show(i.snr,1)}  DM ${show(i.dm,2)}  `
   +`beam ${show(i.beam,0)}`
   +(i.prob===null?"":`  p ${show(i.prob,2)}`);
  c.title=i.name;f.append(a,c);return f}));
}
key.onchange=draw;
order.onclick=()=>{
 down=!down;order.textContent=down?"descending":"ascending";draw();
};
draw();
</script></body></html>
"""


def gallery_item(cut: Cutout, href: str, thumb: bytes, scores: dict) -> dict:
    def number(value):
        value = float(value) if value is not None else math.nan
        return value if math.isfinite(value) else None

    return {
        "name": cut.cand_id,
        "href": quote(href, safe=""),
        "thumb": base64.b64encode(thumb).decode("ascii"),
        "snr": number(cut.snr),
        "dm": number(cut.dm),
        "beam": number(cut.meta.get("beam_id")),
        "prob": number(scores.get("prob")),
    }


def write_gallery(items: list[dict], path) -> None:
    """One page of thumbnails that link to the plots."""
    data = json.dumps(items).replace("<", "\\u003c")
    page = _GALLERY.replace("__COUNT__", html.escape(str(len(items))))
    Path(path).write_text(page.replace("__ITEMS__", data), encoding="utf-8")
