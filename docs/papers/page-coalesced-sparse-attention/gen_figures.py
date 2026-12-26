#!/usr/bin/env python3
"""Generate pure native vector PDF 1.4 publication figures for the Sparse Attention paper.
Zero external dependencies (stdlib Python only); produces infinite-resolution PDF figures
with embedded standard Type-1 Helvetica fonts suitable for direct \\includegraphics in pdflatex.
"""
from __future__ import annotations
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

NAVY   = (0.10, 0.27, 0.55)
TEAL   = (0.08, 0.54, 0.50)
AMBER  = (0.85, 0.48, 0.08)
CORAL  = (0.78, 0.24, 0.22)
SLATE  = (0.36, 0.40, 0.46)
LIGHT  = (0.94, 0.96, 0.98)
GRID   = (0.86, 0.88, 0.90)
DARK   = (0.12, 0.14, 0.18)
WHITE  = (1.00, 1.00, 1.00)
BLUE_BG = (0.90, 0.94, 0.99)
TEAL_BG = (0.89, 0.97, 0.95)
AMB_BG  = (0.99, 0.95, 0.88)


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class VectorPDF:
    def __init__(self, width: float, height: float):
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def _rgb(self, c: tuple[float, float, float]) -> str:
        return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"

    def rect(self, x: float, y: float, w: float, h: float,
             fill=None, stroke=None, lw: float = 0.7):
        self.ops.append("q")
        if fill is not None:
            self.ops.append(f"{self._rgb(fill)} rg")
        if stroke is not None:
            self.ops.append(f"{self._rgb(stroke)} RG {lw:.2f} w")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        if fill is not None and stroke is not None:
            self.ops.append("B")
        elif fill is not None:
            self.ops.append("f")
        elif stroke is not None:
            self.ops.append("S")
        self.ops.append("Q")

    def rrect(self, x: float, y: float, w: float, h: float, r: float = 3.0,
              fill=None, stroke=None, lw: float = 0.7):
        r = min(r, w / 2, h / 2)
        k = 0.5522847498 * r
        self.ops.append("q")
        if fill is not None:
            self.ops.append(f"{self._rgb(fill)} rg")
        if stroke is not None:
            self.ops.append(f"{self._rgb(stroke)} RG {lw:.2f} w")
        self.ops.extend([
            f"{x + r:.2f} {y:.2f} m",
            f"{x + w - r:.2f} {y:.2f} l",
            f"{x + w - r + k:.2f} {y:.2f} {x + w:.2f} {y + r - k:.2f} {x + w:.2f} {y + r:.2f} c",
            f"{x + w:.2f} {y + h - r:.2f} l",
            f"{x + w:.2f} {y + h - r + k:.2f} {x + w - r + k:.2f} {y + h:.2f} {x + w - r:.2f} {y + h:.2f} c",
            f"{x + r:.2f} {y + h:.2f} l",
            f"{x + r - k:.2f} {y + h:.2f} {x:.2f} {y + h - r + k:.2f} {x:.2f} {y + h - r:.2f} c",
            f"{x:.2f} {y + r:.2f} l",
            f"{x:.2f} {y + r - k:.2f} {x + r - k:.2f} {y:.2f} {x + r:.2f} {y:.2f} c",
            "h",
        ])
        if fill is not None and stroke is not None:
            self.ops.append("B")
        elif fill is not None:
            self.ops.append("f")
        elif stroke is not None:
            self.ops.append("S")
        self.ops.append("Q")

    def line(self, x1: float, y1: float, x2: float, y2: float,
             color=DARK, lw: float = 0.7, dash: str | None = None):
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} RG {lw:.2f} w")
        if dash:
            self.ops.append(f"[{dash}] 0 d")
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.ops.append("Q")

    def polyline(self, pts: list[tuple[float, float]], color, lw: float = 1.4, dash: str | None = None):
        if len(pts) < 2:
            return
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} RG {lw:.2f} w 1 J 1 j")
        if dash:
            self.ops.append(f"[{dash}] 0 d")
        self.ops.append(f"{pts[0][0]:.2f} {pts[0][1]:.2f} m")
        for x, y in pts[1:]:
            self.ops.append(f"{x:.2f} {y:.2f} l")
        self.ops.append("S")
        self.ops.append("Q")

    def circle(self, cx: float, cy: float, r: float, fill=None, stroke=None, lw: float = 0.8):
        k = 0.5522847498 * r
        self.ops.append("q")
        if fill is not None:
            self.ops.append(f"{self._rgb(fill)} rg")
        if stroke is not None:
            self.ops.append(f"{self._rgb(stroke)} RG {lw:.2f} w")
        self.ops.extend([
            f"{cx + r:.2f} {cy:.2f} m",
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c",
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c",
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c",
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c",
            "h",
        ])
        if fill is not None and stroke is not None:
            self.ops.append("B")
        elif fill is not None:
            self.ops.append("f")
        else:
            self.ops.append("S")
        self.ops.append("Q")

    def arrow(self, x1: float, y1: float, x2: float, y2: float,
              color=DARK, lw: float = 0.9, head: float = 4.0, dash: str | None = None):
        self.line(x1, y1, x2, y2, color=color, lw=lw, dash=dash)
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 + head * math.cos(ang + 2.65), y2 + head * math.sin(ang + 2.65))
        p2 = (x2 + head * math.cos(ang - 2.65), y2 + head * math.sin(ang - 2.65))
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} rg")
        self.ops.append(f"{x2:.2f} {y2:.2f} m {p1[0]:.2f} {p1[1]:.2f} l {p2[0]:.2f} {p2[1]:.2f} l h f")
        self.ops.append("Q")

    def _approx_width(self, text: str, size: float, bold: bool = False) -> float:
        narrow = set("il1.,:;!|'()[] ")
        wide = set("MWmw@%#")
        w = 0.0
        for ch in text:
            if ch in narrow:
                w += 0.28
            elif ch in wide:
                w += 0.78
            elif ch.isupper():
                w += 0.64
            else:
                w += 0.52
        return w * size * (1.04 if bold else 1.0)

    def text(self, x: float, y: float, s: str, size: float = 8.0,
             bold: bool = False, color=DARK, align: str = "left", rotate: float = 0.0):
        font = "F2" if bold else "F1"
        tw = self._approx_width(s, size, bold)
        dx = -tw / 2.0 if align == "center" else (-tw if align == "right" else 0.0)
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} rg")
        if rotate != 0.0:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.ops.append(f"1 0 0 1 {x:.2f} {y:.2f} cm {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} 0 0 cm")
            self.ops.append(f"BT /{font} {size:.2f} Tf {dx:.2f} 0 Td ({_esc(s)}) Tj ET")
        else:
            self.ops.append(f"BT /{font} {size:.2f} Tf {x + dx:.2f} {y:.2f} Td ({_esc(s)}) Tj ET")
        self.ops.append("Q")

    def save(self, path: Path):
        stream = "\n".join(self.ops).encode("latin1")
        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            (f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
             f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n").encode("latin1"),
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n",
            f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1") + stream + b"\nendstream\nendobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
        out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin1"))
        path.write_bytes(out)


def make_fig1():
    """Fig 1: Split + Gather vs 4KB Page-Coalesced [K_pool, V_pool] + Linear-Stream + Cross-Phase Prefetch."""
    W, H = 504.0, 178.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # Left panel: Conventional Split K/V + Gather QK
    c.rrect(6, 8, 224, 162, r=4, fill=LIGHT, stroke=GRID, lw=0.8)
    c.text(118, 157, "Baseline: Split K/V Buffers + Gather QK", size=8.5, bold=True, color=CORAL, align="center")

    c.rrect(16, 114, 94, 34, r=3, fill=WHITE, stroke=CORAL, lw=0.8)
    c.text(63, 137, "K_cache[pool_u]", size=7.2, bold=True, color=DARK, align="center")
    c.text(63, 126, "2 KB (page A)", size=6.6, color=SLATE, align="center")
    c.text(63, 117, "4 disjoint ptrs", size=6.4, color=CORAL, align="center")

    c.rrect(124, 114, 96, 34, r=3, fill=WHITE, stroke=CORAL, lw=0.8)
    c.text(172, 137, "V_cache[pool_u]", size=7.2, bold=True, color=DARK, align="center")
    c.text(172, 126, "2 KB (page B)", size=6.6, color=SLATE, align="center")
    c.text(172, 117, "2x TLB footprint", size=6.4, color=CORAL, align="center")

    c.rrect(16, 56, 204, 42, r=3, fill=WHITE, stroke=SLATE, lw=0.7)
    c.text(118, 86, "Gather QK: 128 iterations (p = 0..127)", size=7.2, bold=True, color=DARK, align="center")
    c.text(118, 75, "4x 128-bit load + 3x vinserti32x4 per step", size=6.7, color=CORAL, align="center")
    c.text(118, 64, "8x vpbroadcastd(Q) + 8x vdpbf16ps", size=6.7, color=SLATE, align="center")

    c.arrow(63, 114, 63, 98, color=CORAL, lw=0.9)
    c.arrow(172, 114, 172, 98, color=CORAL, lw=0.9, dash="2 2")

    c.rrect(16, 16, 204, 28, r=3, fill=(0.99, 0.93, 0.93), stroke=CORAL, lw=0.6)
    c.text(118, 32, "Bottlenecks: shuffle port saturation, 2x sTLB", size=6.8, bold=True, color=CORAL, align="center")
    c.text(118, 22, "entries per pool, unhidden L3/DRAM latency", size=6.6, color=SLATE, align="center")

    # Arrow between panels
    c.arrow(233, 90, 249, 90, color=NAVY, lw=1.4, head=5.0)

    # Right panel: Unified 4KB Page-Coalesced [K_pool, V_pool] + Linear-Stream + Prefetch
    c.rrect(252, 8, 246, 162, r=4, fill=BLUE_BG, stroke=NAVY, lw=0.9)
    c.text(375, 157, "Ours: 4 KB Page-Coalesced [K, V] + Linear-Stream", size=8.5, bold=True, color=NAVY, align="center")

    # Single 4KB page bar
    c.rrect(262, 114, 226, 34, r=3, fill=WHITE, stroke=NAVY, lw=1.0)
    c.rect(264, 116, 110, 30, fill=(0.82, 0.90, 0.99), stroke=NAVY, lw=0.5)
    c.rect(376, 116, 110, 30, fill=TEAL_BG, stroke=TEAL, lw=0.5)
    c.text(319, 134, "K_pool (2048 B)", size=7.2, bold=True, color=NAVY, align="center")
    c.text(319, 122, "[32x 64B linear ZMM]", size=6.3, color=DARK, align="center")
    c.text(431, 134, "V_pool (2048 B)", size=7.2, bold=True, color=TEAL, align="center")
    c.text(431, 122, "[2x 1024B BF16 pairs]", size=6.3, color=DARK, align="center")
    c.text(375, 105, "Single 4096-byte OS page per kpool=4 slot (1 TLB entry for K+V)", size=6.4, bold=True, color=NAVY, align="center")

    # QK & PV phases with cross-phase prefetch arrows
    c.rrect(262, 54, 108, 44, r=3, fill=WHITE, stroke=NAVY, lw=0.8)
    c.text(316, 86, "2-Pool Linear QK", size=7.2, bold=True, color=NAVY, align="center")
    c.text(316, 75, "32x aligned 64B load", size=6.5, color=DARK, align="center")
    c.text(316, 65, "0 gathers, 16x dpbf16", size=6.5, color=TEAL, align="center")
    c.text(316, 57, "+ prefetch(V_pool)", size=6.3, bold=True, color=AMBER, align="center")

    c.rrect(380, 54, 108, 44, r=3, fill=WHITE, stroke=TEAL, lw=0.8)
    c.text(434, 86, "Hoisted PV Update", size=7.2, bold=True, color=TEAL, align="center")
    c.text(434, 75, "V already L1-warm", size=6.5, color=DARK, align="center")
    c.text(434, 65, "if (!any_resc) hoisted", size=6.5, color=TEAL, align="center")
    c.text(434, 57, "+ prefetch(K_next)", size=6.3, bold=True, color=AMBER, align="center")

    c.arrow(370, 76, 380, 76, color=AMBER, lw=1.0, head=3.5)

    c.rrect(262, 16, 226, 28, r=3, fill=TEAL_BG, stroke=TEAL, lw=0.6)
    c.text(375, 32, "1.79x faster at 64K ctx (16T) | 0-ULP batch-invariant", size=6.8, bold=True, color=TEAL, align="center")
    c.text(375, 22, "Identical lane-4 reduction tree across nb = 1, 4, 2048", size=6.5, color=DARK, align="center")

    c.save(OUT / "fig1_page_layout.pdf")


def make_fig2():
    """Fig 2: (a) 16T multi-token QSA working-set scaling (8K->64K) and (b) 4-pool BF16 indexer ablation."""
    W, H = 504.0, 174.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # --- Left Panel: 16T QSA multi-token scaling (8K..64K) ---
    lx0, ly0, lw, lh = 36.0, 32.0, 204.0, 114.0
    c.text(lx0 + lw / 2, 160, "(a) 16T Sparse QSA Kernel Latency (nb=2048, 1 KV head)", size=7.8, bold=True, color=DARK, align="center")
    c.rect(lx0, ly0, lw, lh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax = 52.0
    for yv in [0, 10, 20, 30, 40, 50]:
        yy = ly0 + (yv / ymax) * lh
        c.line(lx0, yy, lx0 + lw, yy, color=GRID, lw=0.5)
        c.text(lx0 - 4, yy - 2.5, str(yv), size=6.6, color=SLATE, align="right")
    c.text(10, ly0 + lh / 2, "Latency (ms)", size=7.0, bold=True, color=DARK, align="center", rotate=90)

    ctxs = ["8K", "16K", "32K", "64K"]
    xs = [lx0 + 24 + i * 52 for i in range(4)]
    # Mark L3 boundary (32 MiB)
    x_l3 = xs[2]
    c.line(x_l3, ly0, x_l3, ly0 + lh, color=AMBER, lw=0.7, dash="2 2")
    c.text(x_l3 - 3, ly0 + lh - 9, "32 MiB L3", size=6.0, bold=True, color=AMBER, align="right")

    series = [
        ("gather+split",  [22.3, 23.8, 24.6, 46.6], CORAL, "3 2"),
        ("lin+split",     [21.8, 23.0, 24.4, 37.1], AMBER, "1 1"),
        ("lin+4KB",       [20.9, 21.6, 22.3, 32.1], NAVY,  None),
        ("lin+4KB+pf",    [23.1, 22.0, 16.1, 26.0], TEAL,  None),
    ]
    for label, vals, col, dash in series:
        pts = [(xs[i], ly0 + (vals[i] / ymax) * lh) for i in range(4)]
        c.polyline(pts, color=col, lw=1.5, dash=dash)
        for px, py in pts:
            c.circle(px, py, 2.3, fill=col, stroke=WHITE, lw=0.4)

    for i, lbl in enumerate(ctxs):
        c.text(xs[i], ly0 - 10, lbl, size=6.8, color=DARK, align="center")
    c.text(lx0 + lw / 2, 8, "Context Length (512 selected pools / query)", size=6.8, color=SLATE, align="center")

    # Speedup annotation at 64K
    y_top = ly0 + (46.6 / ymax) * lh
    y_bot = ly0 + (26.0 / ymax) * lh
    c.arrow(xs[3] + 9, y_top - 2, xs[3] + 9, y_bot + 2, color=TEAL, lw=1.0, head=3.2)
    c.text(xs[3] + 13, (y_top + y_bot) / 2 - 2, "1.79x", size=6.8, bold=True, color=TEAL, align="left")

    # Compact legend top-left
    leg_x, leg_y = lx0 + 6, ly0 + lh - 10
    for idx, (label, _, col, dash) in enumerate(series):
        yy = leg_y - idx * 9.5
        c.line(leg_x, yy + 2.5, leg_x + 12, yy + 2.5, color=col, lw=1.4, dash=dash)
        c.text(leg_x + 15, yy, label, size=6.2, color=DARK)

    # --- Right Panel: 4-Pool BF16 Indexer Scorer (4K..64K) ---
    rx0, ry0, rw, rh = 286.0, 32.0, 206.0, 114.0
    c.text(rx0 + rw / 2, 160, "(b) Sparse Indexer Scorer (4 queries, 1T, inh=4)", size=7.8, bold=True, color=DARK, align="center")
    c.rect(rx0, ry0, rw, rh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax2 = 640.0
    for yv in [0, 150, 300, 450, 600]:
        yy = ry0 + (yv / ymax2) * rh
        c.line(rx0, yy, rx0 + rw, yy, color=GRID, lw=0.5)
        c.text(rx0 - 4, yy - 2.5, str(yv), size=6.6, color=SLATE, align="right")
    c.text(257, ry0 + rh / 2, "Latency (us / 4q)", size=7.0, bold=True, color=DARK, align="center", rotate=90)

    ictxs = ["4K", "8K", "16K", "32K", "64K"]
    fp32_v = [46.0, 87.0, 162.8, 295.6, 591.9]
    bf1_v  = [36.4, 73.8, 123.6, 239.0, 474.1]
    pk4_v  = [16.6, 32.7,  53.3, 106.5, 212.6]
    bw = 9.0
    for i, lbl in enumerate(ictxs):
        gx = rx0 + 16 + i * 38.5
        for j, (val, col) in enumerate([(fp32_v[i], CORAL), (bf1_v[i], AMBER), (pk4_v[i], TEAL)]):
            bh = (val / ymax2) * rh
            c.rect(gx + j * (bw + 1.2), ry0, bw, bh, fill=col, stroke=None)
        c.text(gx + 15, ry0 - 10, lbl, size=6.8, color=DARK, align="center")
        if i in (2, 4):
            ratio = fp32_v[i] / pk4_v[i]
            bh_p = (pk4_v[i] / ymax2) * rh
            c.text(gx + 2 * (bw + 1.2) + bw / 2, ry0 + bh_p + 3, f"{ratio:.1f}x", size=6.2, bold=True, color=TEAL, align="center")
    c.text(rx0 + rw / 2, 8, "Context Length (n_pools = ctx / 4)", size=6.8, color=SLATE, align="center")

    for idx, (lbl, col) in enumerate([("FP32 scalar-pool", CORAL), ("BF16 1-pool", AMBER), ("BF16 4-pool pk4 (ours)", TEAL)]):
        yy = ry0 + rh - 11 - idx * 10
        c.rect(rx0 + 6, yy, 8, 6, fill=col)
        c.text(rx0 + 17, yy + 0.5, lbl, size=6.3, color=DARK)

    c.save(OUT / "fig2_qsa_scaling.pdf")


def make_fig3():
    """Fig 3: Exact O(n) 11-bit Radix+Bitset Top-K vs Min-Heap+qsort (k=512 and k=2048, 4K->128K)."""
    W, H = 504.0, 168.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # Panel (a): k_top = 512 (Qwen4 QSA)
    def panel(x0, title, labels, heap_v, rad_v, ymax, yticks, xlab):
        y0, w, h = 30.0, 206.0, 110.0
        c.text(x0 + w / 2, 154, title, size=7.8, bold=True, color=DARK, align="center")
        c.rect(x0, y0, w, h, fill=LIGHT, stroke=GRID, lw=0.6)
        for yv in yticks:
            yy = y0 + (yv / ymax) * h
            c.line(x0, yy, x0 + w, yy, color=GRID, lw=0.5)
            c.text(x0 - 4, yy - 2.5, str(yv), size=6.5, color=SLATE, align="right")
        n = len(labels)
        step = (w - 30) / max(1, n - 1)
        xs = [x0 + 15 + i * step for i in range(n)]
        pts_h = [(xs[i], y0 + (heap_v[i] / ymax) * h) for i in range(n)]
        pts_r = [(xs[i], y0 + (rad_v[i] / ymax) * h) for i in range(n)]
        c.polyline(pts_h, color=CORAL, lw=1.6, dash="3 2")
        c.polyline(pts_r, color=NAVY, lw=1.8)
        for i in range(n):
            c.circle(pts_h[i][0], pts_h[i][1], 2.4, fill=CORAL, stroke=WHITE, lw=0.4)
            c.circle(pts_r[i][0], pts_r[i][1], 2.4, fill=NAVY, stroke=WHITE, lw=0.4)
            c.text(xs[i], y0 - 10, labels[i], size=6.5, color=DARK, align="center")
            sp = heap_v[i] / rad_v[i]
            if i in (0, n // 2, n - 1):
                c.text(xs[i], pts_r[i][1] + 5, f"{sp:.1f}x", size=6.2, bold=True, color=NAVY, align="center")
        c.text(x0 + w / 2, 7, xlab, size=6.7, color=SLATE, align="center")
        # Legend
        c.line(x0 + 7, y0 + h - 9, x0 + 21, y0 + h - 9, color=CORAL, lw=1.5, dash="3 2")
        c.text(x0 + 24, y0 + h - 11.5, "Min-heap + qsort", size=6.3, color=DARK)
        c.line(x0 + 7, y0 + h - 19, x0 + 21, y0 + h - 19, color=NAVY, lw=1.7)
        c.text(x0 + 24, y0 + h - 21.5, "11-bit radix + bitset (exact)", size=6.3, color=DARK)

    c.text(10, 85, "Latency (us / query)", size=7.0, bold=True, color=DARK, align="center", rotate=90)
    panel(
        36.0, "(a) Qwen4 QSA Selection (k = 512 pools)",
        ["4K", "8K", "16K", "32K", "64K", "128K"],
        [15.65, 18.78, 23.04, 29.22, 38.17, 52.67],
        [2.20,  3.23,  5.68,  10.49, 21.68, 45.98],
        60.0, [0, 15, 30, 45, 60], "Context Length (n = ctx / 4)"
    )
    panel(
        286.0, "(b) DSA / DeepSeek Selection (k = 2048)",
        ["16K", "32K", "64K", "128K"],
        [113.01, 341.05, 517.47, 660.47],
        [8.31,   14.38,  26.29,  47.40],
        720.0, [0, 180, 360, 540, 720], "Context Length (n = ctx / 4)"
    )
    c.save(OUT / "fig3_radix_topk.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 vector PDF figures in", OUT)
