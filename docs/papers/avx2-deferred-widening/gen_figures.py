#!/usr/bin/env python3
"""Generate pure native vector PDF 1.4 publication figures for the AVX2 Deferred Widening paper.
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
              color=DARK, lw: float = 0.9, head: float = 4.0):
        self.line(x1, y1, x2, y2, color=color, lw=lw)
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
    """Fig 1: Exact INT16 worst-case accumulation envelopes vs 32,767 ceiling across formats."""
    W, H = 504.0, 168.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # Left: instruction pipeline comparison (vpsignb M=1 vs unsigned deferred M)
    c.rrect(6, 10, 206, 148, r=4, fill=LIGHT, stroke=GRID, lw=0.8)
    c.text(109, 145, "(a) AVX2 Inner-Loop Instruction Cost", size=8.0, bold=True, color=DARK, align="center")

    c.rrect(14, 92, 190, 44, r=3, fill=(0.99, 0.93, 0.93), stroke=CORAL, lw=0.7)
    c.text(109, 125, "Standard Signed AVX2 (M = 1)", size=7.2, bold=True, color=CORAL, align="center")
    c.text(109, 114, "vpabsb + vpsignb + vpmaddubsw", size=6.6, color=DARK, align="center")
    c.text(109, 104, "+ vpmaddwd + vpaddd  (every 4 weights)", size=6.6, color=DARK, align="center")
    c.text(109, 95, "4.0 vector ops / 4 MACs per token", size=6.3, bold=True, color=CORAL, align="center")

    c.arrow(109, 92, 109, 77, color=NAVY, lw=1.2, head=4.0)

    c.rrect(14, 18, 190, 58, r=3, fill=TEAL_BG, stroke=TEAL, lw=0.8)
    c.text(109, 65, "Unsigned Deferred Widening (M = 2..8)", size=7.2, bold=True, color=TEAL, align="center")
    c.text(109, 54, "Shift w_u = w + b in [0, W_max]; bias via sum(x)", size=6.4, color=DARK, align="center")
    c.text(109, 44, "M x (vpmaddubsw + vpaddw) -> 1x vpmaddwd", size=6.6, bold=True, color=NAVY, align="center")
    c.text(109, 33, "0 vpabsb, 0 vpsignb, 1/M vpmaddwd", size=6.5, color=TEAL, align="center")
    c.text(109, 22, "2.12 - 2.50 ops / 4 MACs (up to 1.90x)", size=6.4, bold=True, color=TEAL, align="center")

    # Right: Worst-case INT16 envelope bar chart vs 32,767 ceiling
    rx0, ry0, rw, rh = 248.0, 30.0, 246.0, 112.0
    c.text(rx0 + rw / 2, 152, "(b) Worst-Case INT16 Sum |S_16| <= 32,767", size=8.0, bold=True, color=DARK, align="center")
    c.rect(rx0, ry0, rw, rh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax = 36000.0
    for yv in [0, 8000, 16000, 24000, 32000]:
        yy = ry0 + (yv / ymax) * rh
        c.line(rx0, yy, rx0 + rw, yy, color=GRID, lw=0.5)
        c.text(rx0 - 4, yy - 2.5, f"{yv // 1000}k", size=6.4, color=SLATE, align="right")

    # INT16_MAX red dashed ceiling
    y_ceil = ry0 + (32767.0 / ymax) * rh
    c.line(rx0, y_ceil, rx0 + rw, y_ceil, color=CORAL, lw=1.1, dash="3 2")
    c.text(rx0 + rw - 3, y_ceil + 2.5, "INT16_MAX = 32,767 (exact overflow bound)", size=6.1, bold=True, color=CORAL, align="right")

    bars = [
        ("Q4_K",    "M=8", 30480, NAVY),
        ("Q5_K",    "M=4", 31496, NAVY),
        ("Q6_K",    "M=2", 32004, NAVY),
        ("IQ3_XXS", "M=2", 31496, NAVY),
        ("MXFP4",   "M=4", 24384, TEAL),
        ("Q8_0*",   "M=2", 31620, AMBER),
        ("IQ4_XS*", "M=2", 32640, AMBER),
    ]
    bw = 22.0
    gap = 11.5
    for i, (name, mlbl, val, col) in enumerate(bars):
        bx = rx0 + 10 + i * (bw + gap)
        bh = (val / ymax) * rh
        c.rect(bx, ry0, bw, bh, fill=col, stroke=None)
        c.text(bx + bw / 2, ry0 + bh - 9, mlbl, size=6.0, bold=True, color=WHITE, align="center")
        c.text(bx + bw / 2, ry0 + bh + 2.5, f"{val/1000:.1f}k", size=5.7, color=DARK, align="center")
        c.text(bx + bw / 2, ry0 - 9, name, size=6.0, color=DARK, align="center")

    c.text(rx0 + rw / 2, 7, "Blue/Teal: 0-ULP bit-exact (|x|<=127) | Amber*: --fast-act (|x|<=31 or 34)", size=6.1, color=SLATE, align="center")
    c.save(OUT / "fig1_overflow_horizon.pdf")


def make_fig2():
    """Fig 2: Isolated 1T AVX2 throughput (GMAC/s) across M=1..8 on Zen 2 and Haswell."""
    W, H = 504.0, 170.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # Panel (a): Micro-ablation M=1..8 on Zen 2 vs Haswell
    lx0, ly0, lw, lh = 36.0, 32.0, 206.0, 110.0
    c.text(lx0 + lw / 2, 155, "(a) Isolated 1T Kernel Scaling (Zen 2 vs Haswell)", size=7.8, bold=True, color=DARK, align="center")
    c.rect(lx0, ly0, lw, lh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax = 80.0
    for yv in [0, 20, 40, 60, 80]:
        yy = ly0 + (yv / ymax) * lh
        c.line(lx0, yy, lx0 + lw, yy, color=GRID, lw=0.5)
        c.text(lx0 - 4, yy - 2.5, str(yv), size=6.5, color=SLATE, align="right")
    c.text(10, ly0 + lh / 2, "Throughput (GMAC/s)", size=7.0, bold=True, color=DARK, align="center", rotate=90)

    labels = ["vpsignb", "U M=1", "U M=2", "U M=4", "U M=8"]
    z2 = [36.49, 47.76, 60.90, 66.71, 69.44]
    hw = [38.37, 41.88, 59.89, 58.47, 67.56]
    xs = [lx0 + 18 + i * 42.5 for i in range(5)]
    pts_z2 = [(xs[i], ly0 + (z2[i] / ymax) * lh) for i in range(5)]
    pts_hw = [(xs[i], ly0 + (hw[i] / ymax) * lh) for i in range(5)]
    c.polyline(pts_z2, color=NAVY, lw=1.8)
    c.polyline(pts_hw, color=TEAL, lw=1.6, dash="3 2")
    for i in range(5):
        c.circle(pts_z2[i][0], pts_z2[i][1], 2.5, fill=NAVY, stroke=WHITE, lw=0.4)
        c.circle(pts_hw[i][0], pts_hw[i][1], 2.5, fill=TEAL, stroke=WHITE, lw=0.4)
        c.text(xs[i], ly0 - 10, labels[i], size=6.3, color=DARK, align="center")
    c.text(xs[4] - 2, pts_z2[4][1] + 4, "69.4 (1.90x)", size=6.2, bold=True, color=NAVY, align="right")
    c.text(xs[4] - 2, pts_hw[4][1] - 10, "67.6 (1.76x)", size=6.2, bold=True, color=TEAL, align="right")

    c.line(lx0 + 6, ly0 + lh - 10, lx0 + 20, ly0 + lh - 10, color=NAVY, lw=1.8)
    c.text(lx0 + 23, ly0 + lh - 12.5, "Zen 2 (EPYC 7502P, 1T)", size=6.3, color=DARK)
    c.line(lx0 + 6, ly0 + lh - 20, lx0 + 20, ly0 + lh - 20, color=TEAL, lw=1.6, dash="3 2")
    c.text(lx0 + 23, ly0 + lh - 22.5, "Haswell (Xeon E5-1650 v3, 1T)", size=6.3, color=DARK)
    c.text(lx0 + lw / 2, 8, "Inner-Loop Accumulator Strategy (k = 2048)", size=6.6, color=SLATE, align="center")

    # Panel (b): Production repacked 2048x2048 GEMM (b64, Zen 2 1T) exact vs --fast-act
    rx0, ry0, rw, rh = 286.0, 32.0, 208.0, 110.0
    c.text(rx0 + rw / 2, 155, "(b) Production Repacked Kernels (Zen 2 1T, b=64)", size=7.8, bold=True, color=DARK, align="center")
    c.rect(rx0, ry0, rw, rh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax2 = 70.0
    for yv in [0, 20, 40, 60]:
        yy = ry0 + (yv / ymax2) * rh
        c.line(rx0, yy, rx0 + rw, yy, color=GRID, lw=0.5)
        c.text(rx0 - 4, yy - 2.5, str(yv), size=6.5, color=SLATE, align="right")

    fmts = [
        ("IQ3_S",   61.70, None),
        ("Q4_K",    58.79, None),
        ("IQ3_XXS", 52.66, None),
        ("IQ1_M",   50.18, None),
        ("Q6_K",    44.19, None),
        ("Q5_K",    42.33, None),
        ("Q8_0",    44.58, 54.36),
        ("IQ4_XS",  41.61, 52.66),
    ]
    step = 24.5
    for i, (fn, ex, fa) in enumerate(fmts):
        gx = rx0 + 8 + i * step
        if fa is None:
            bh = (ex / ymax2) * rh
            c.rect(gx + 3, ry0, 13, bh, fill=NAVY)
            c.text(gx + 9.5, ry0 + bh + 2.5, f"{ex:.0f}", size=5.8, color=DARK, align="center")
        else:
            bh1 = (ex / ymax2) * rh
            bh2 = (fa / ymax2) * rh
            c.rect(gx, ry0, 9, bh1, fill=SLATE)
            c.rect(gx + 9.5, ry0, 9, bh2, fill=AMBER)
            c.text(gx + 14, ry0 + bh2 + 2.5, f"+{100*(fa/ex-1):.0f}%", size=5.7, bold=True, color=AMBER, align="center")
        c.text(gx + 9.5, ry0 - 10, fn, size=5.7, color=DARK, align="center")

    c.rect(rx0 + 6, ry0 + rh - 11, 7, 5.5, fill=NAVY)
    c.text(rx0 + 15, ry0 + rh - 10.5, "Bit-exact deferred", size=6.0, color=DARK)
    c.rect(rx0 + 95, ry0 + rh - 11, 7, 5.5, fill=AMBER)
    c.text(rx0 + 104, ry0 + rh - 10.5, "--fast-act (6-bit)", size=6.0, color=DARK)
    c.text(rx0 + rw / 2, 8, "GGUF Weight Format (2048x2048)", size=6.6, color=SLATE, align="center")

    c.save(OUT / "fig2_avx2_ablation.pdf")


def make_fig3():
    """Fig 3: End-to-End Qwen4-35B-A3B Quality vs Speed (Haswell PPL/KL + Zen 2 10K QSA)."""
    W, H = 504.0, 166.0
    c = VectorPDF(W, H)
    c.rect(0, 0, W, H, fill=WHITE)

    # Panel (a): Quality vs Speed scatter (Beagle PPL n=590 vs Haswell pp684 tok/s)
    lx0, ly0, lw, lh = 38.0, 30.0, 206.0, 110.0
    c.text(lx0 + lw / 2, 152, "(a) Quality vs Speed on Haswell (Qwen4-35B)", size=7.8, bold=True, color=DARK, align="center")
    c.rect(lx0, ly0, lw, lh, fill=LIGHT, stroke=GRID, lw=0.6)

    xmin, xmax = 58.0, 73.0
    ymin, ymax = 8.8, 10.6
    for xv in [60, 64, 68, 72]:
        xx = lx0 + ((xv - xmin) / (xmax - xmin)) * lw
        c.line(xx, ly0, xx, ly0 + lh, color=GRID, lw=0.5)
        c.text(xx, ly0 - 10, str(xv), size=6.4, color=SLATE, align="center")
    for yv in [9.0, 9.5, 10.0, 10.5]:
        yy = ly0 + ((ymax - yv) / (ymax - ymin)) * lh  # inverted: lower PPL is higher (better)!
        c.line(lx0, yy, lx0 + lw, yy, color=GRID, lw=0.5)
        c.text(lx0 - 4, yy - 2.5, f"{yv:.1f}", size=6.4, color=SLATE, align="right")
    c.text(10, ly0 + lh / 2, "Beagle PPL (lower = better)", size=6.8, bold=True, color=DARK, align="center", rotate=90)
    c.text(lx0 + lw / 2, 8, "Haswell 12T Prefill Throughput (tok/s)", size=6.6, color=SLATE, align="center")

    def pt(tps, ppl):
        return (lx0 + ((tps - xmin) / (xmax - xmin)) * lw,
                ly0 + ((ymax - ppl) / (ymax - ymin)) * lh)

    pairs = [
        ("Q8_0",    (66.6, 9.2782), (70.7, 9.1898), NAVY),
        ("Q4T-v1",  (64.5, 9.3383), (68.8, 8.9985), TEAL),
        ("IQ3_XXS", (60.8, 10.3968),(63.4, 10.0581), CORAL),
    ]
    for name, p_ex, p_fa, col in pairs:
        a = pt(*p_ex)
        b = pt(*p_fa)
        c.arrow(a[0], a[1], b[0], b[1], color=col, lw=1.1, head=3.5)
        c.circle(a[0], a[1], 3.0, fill=WHITE, stroke=col, lw=1.2)
        c.circle(b[0], b[1], 3.2, fill=col, stroke=WHITE, lw=0.5)
        dy = -10 if name == "Q8_0" else 5
        c.text(b[0] + 2, b[1] + dy, f"{name}", size=6.4, bold=True, color=col)

    c.circle(lx0 + 12, ly0 + 18, 2.8, fill=WHITE, stroke=DARK, lw=1.1)
    c.text(lx0 + 18, ly0 + 15.5, "Exact (|x|<=127)", size=6.1, color=DARK)
    c.circle(lx0 + 12, ly0 + 8, 3.0, fill=DARK, stroke=WHITE, lw=0.4)
    c.text(lx0 + 18, ly0 + 5.5, "--fast-act (6-bit)", size=6.1, color=DARK)

    # Panel (b): Zen 2 32C EPYC 7502P Qwen4-35B Q8_0 end-to-end prefill
    rx0, ry0, rw, rh = 286.0, 30.0, 208.0, 110.0
    c.text(rx0 + rw / 2, 152, "(b) Zen 2 32C End-to-End Qwen4-35B Q8_0", size=7.8, bold=True, color=DARK, align="center")
    c.rect(rx0, ry0, rw, rh, fill=LIGHT, stroke=GRID, lw=0.6)

    ymax2 = 280.0
    for yv in [0, 70, 140, 210, 280]:
        yy = ry0 + (yv / ymax2) * rh
        c.line(rx0, yy, rx0 + rw, yy, color=GRID, lw=0.5)
        c.text(rx0 - 4, yy - 2.5, str(yv), size=6.4, color=SLATE, align="right")
    c.text(258, ry0 + rh / 2, "Prefill (tok/s)", size=6.8, bold=True, color=DARK, align="center", rotate=90)

    groups = [
        ("684 tok\n(-b 512)",    192.3, 205.9),
        ("2.6K QSA\n(-b 2048)",  223.9, 235.1),
        ("10K QSA\n(-b 2048)",   218.9, 250.7),
    ]
    bw = 22.0
    for i, (lbl, ex, fa) in enumerate(groups):
        gx = rx0 + 18 + i * 64.0
        h1 = (ex / ymax2) * rh
        h2 = (fa / ymax2) * rh
        c.rect(gx, ry0, bw, h1, fill=NAVY)
        c.rect(gx + bw + 3, ry0, bw, h2, fill=AMBER)
        c.text(gx + bw / 2, ry0 + h1 + 2.5, f"{ex:.1f}", size=6.0, color=NAVY, align="center")
        c.text(gx + bw + 3 + bw / 2, ry0 + h2 + 2.5, f"{fa:.1f}", size=6.0, bold=True, color=AMBER, align="center")
        c.text(gx + bw + 1.5, ry0 - 10, lbl.split("\n")[0], size=6.3, color=DARK, align="center")

    c.rect(rx0 + 6, ry0 + rh - 11, 7, 5.5, fill=NAVY)
    c.text(rx0 + 15, ry0 + rh - 10.5, "Bit-exact (default)", size=6.1, color=DARK)
    c.rect(rx0 + 96, ry0 + rh - 11, 7, 5.5, fill=AMBER)
    c.text(rx0 + 105, ry0 + rh - 10.5, "--fast-act (+14.5% @ 10K)", size=6.1, color=DARK)
    c.text(rx0 + rw / 2, 8, "AMD EPYC 7502P (32T, 100% plain == MTP parity)", size=6.3, color=SLATE, align="center")

    c.save(OUT / "fig3_pareto_quality.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 vector PDF figures in", OUT)
