#!/usr/bin/env python3
"""Generate pure native vector PDF 1.4 publication figures for the Q3T Dual-LUT MoE paper.
Zero external dependencies (stdlib Python only); infinite-resolution vector PDFs with Type-1 Helvetica fonts.
"""
from __future__ import annotations
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

NAVY     = (0.10, 0.27, 0.55)
BLUE     = (0.17, 0.42, 0.69)
TEAL     = (0.05, 0.58, 0.53)
GREEN    = (0.08, 0.50, 0.24)
AMBER    = (0.85, 0.47, 0.04)
CORAL    = (0.77, 0.19, 0.19)
SLATE    = (0.44, 0.50, 0.56)
GRAY     = (0.58, 0.64, 0.72)
LIGHT    = (0.94, 0.96, 0.98)
GRID     = (0.86, 0.88, 0.91)
DARK     = (0.12, 0.14, 0.18)
WHITE    = (1.00, 1.00, 1.00)
BLUE_BG  = (0.88, 0.94, 0.99)
TEAL_BG  = (0.84, 0.97, 0.95)
AMB_BG   = (0.99, 0.95, 0.84)
GREEN_BG = (0.86, 0.98, 0.90)
RED_BG   = (0.99, 0.88, 0.88)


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

    def circle(self, cx: float, cy: float, r: float, fill=None, stroke=None, lw: float = 0.7):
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
        elif stroke is not None:
            self.ops.append("S")
        self.ops.append("Q")

    def diamond(self, cx: float, cy: float, r: float, fill=None, stroke=None, lw: float = 0.7):
        self.ops.append("q")
        if fill is not None:
            self.ops.append(f"{self._rgb(fill)} rg")
        if stroke is not None:
            self.ops.append(f"{self._rgb(stroke)} RG {lw:.2f} w")
        self.ops.append(f"{cx:.2f} {cy+r:.2f} m {cx+r:.2f} {cy:.2f} l {cx:.2f} {cy-r:.2f} l {cx-r:.2f} {cy:.2f} l h")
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
            self.ops.append(f"1 0 0 1 {x:.2f} {y:.2f} cm")
            self.ops.append(f"{c:.5f} {sn:.5f} {-sn:.5f} {c:.5f} 0 0 cm")
            self.ops.append(f"BT /{font} {size:.2f} Tf {dx:.2f} 0 Td ({_esc(s)}) Tj ET")
        else:
            self.ops.append(f"BT /{font} {size:.2f} Tf {x + dx:.2f} {y:.2f} Td ({_esc(s)}) Tj ET")
        self.ops.append("Q")

    def save(self, path: Path):
        stream = "\n".join(self.ops).encode("latin-1")
        objs: list[bytes] = []
        objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
        objs.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
        objs.append(
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode("latin-1")
        )
        objs.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n")
        objs.append(b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >> endobj\n")
        objs.append(
            f"6 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n"
        )
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offs = [0]
        for ob in objs:
            offs.append(len(out))
            out.extend(ob)
        xref = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
        out.extend(b"0000000000 65535 f \n")
        for off in offs[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
        path.write_bytes(out)


def make_fig1():
    """Fig 1: Q3T 448B (7 Cache-Line) Tile Layout & Dual-LUT vpternlogd + vpshufb Datapath."""
    p = VectorPDF(540, 215)
    p.text(122, 200, "(a) Q3tTile: 448 B = 7 Cache Lines (3.50 bpw)", size=9.0, bold=True, color=NAVY, align="center")
    p.text(398, 200, "(b) Dual-LUT Unpack (0 Mask Regs, 3 Loads/512 w)", size=9.0, bold=True, color=NAVY, align="center")

    lines = [
        ("CL 0 (0..63 B)",    "d0[16] FP16 (32B) | d1[16] FP16 (32B)", BLUE_BG, BLUE),
        ("CL 1 (64..127 B)",  "ql0[0][64]  Grp 0 low-2b (cols 0..15)", TEAL_BG, TEAL),
        ("CL 2 (128..191 B)", "ql0[1][64]  Grp 0 low-2b (cols 16..31)", TEAL_BG, TEAL),
        ("CL 3 (192..255 B)", "qh0[64]     Grp 0 high-1b (8 bits/byte)", AMB_BG, AMBER),
        ("CL 4 (256..319 B)", "ql1[0][64]  Grp 1 low-2b (cols 32..47)", BLUE_BG, BLUE),
        ("CL 5 (320..383 B)", "ql1[1][64]  Grp 1 low-2b (cols 48..63)", BLUE_BG, BLUE),
        ("CL 6 (384..447 B)", "qh1[64]     Grp 1 high-1b (8 bits/byte)", AMB_BG, AMBER),
    ]
    for i, (cl, desc, bg, ec) in enumerate(lines):
        y = 171 - i * 24.5
        p.rrect(8, y, 232, 20.5, r=3.0, fill=bg, stroke=ec, lw=0.8)
        p.text(14, y + 7.2, cl, size=7.1, bold=True, color=NAVY)
        p.text(85, y + 7.2, desc, size=7.0, color=DARK)
    p.text(124, 9, "16 rows x 64 cols = 1,024 weights  |  -22.2% vs Q4T (576 B)", size=7.2, color=SLATE, align="center")

    # Right panel: Dual-LUT datapath
    # Top row: ql0[0] and qh0
    p.rrect(260, 162, 126, 28, r=3.5, fill=TEAL_BG, stroke=TEAL, lw=0.85)
    p.text(323, 178, "ql0[0] (64B load)", size=7.4, bold=True, color=NAVY, align="center")
    p.text(323, 167, "[lo3 | lo2 | lo1 | lo0]", size=6.9, color=DARK, align="center")

    p.rrect(402, 162, 130, 28, r=3.5, fill=AMB_BG, stroke=AMBER, lw=0.85)
    p.text(467, 178, "qh0 (64B load)", size=7.4, bold=True, color=NAVY, align="center")
    p.text(467, 167, "[h7 h6 h5 h4 h3 h2 h1 h0]", size=6.9, color=DARK, align="center")

    # Pair extract hp
    p.rrect(402, 122, 130, 25, r=3.5, fill=(1.0, 0.98, 0.91), stroke=AMBER, lw=0.8)
    p.text(467, 136, "hp = (qh << 2) & 0x0C", size=7.2, bold=True, color=DARK, align="center")
    p.text(467, 126, "bit 2 = h0,  bit 3 = h1", size=6.8, color=SLATE, align="center")
    p.arrow(467, 162, 467, 147.5, color=AMBER, lw=0.9)

    # vpternlogd boxes
    p.rrect(260, 77, 128, 28, r=3.5, fill=BLUE_BG, stroke=BLUE, lw=0.85)
    p.text(324, 93, "vpternlogd(ql, 0x03, hp, 0xEA)", size=6.8, bold=True, color=NAVY, align="center")
    p.text(324, 82, "idx0 = [h1, h0, lo0[1:0]]", size=6.8, color=DARK, align="center")

    p.rrect(402, 77, 130, 28, r=3.5, fill=BLUE_BG, stroke=BLUE, lw=0.85)
    p.text(467, 93, "vpternlogd(ql>>2, 0x03, hp, 0xEA)", size=6.7, bold=True, color=NAVY, align="center")
    p.text(467, 82, "idx1 = [h1, h0, lo1[1:0]]", size=6.8, color=DARK, align="center")

    p.arrow(308, 162, 308, 105.5, color=TEAL, lw=0.9)
    p.arrow(342, 162, 424, 105.5, color=TEAL, lw=0.8, dash="2 2")
    p.arrow(440, 122, 355, 105.5, color=AMBER, lw=0.9)
    p.arrow(475, 122, 475, 105.5, color=AMBER, lw=0.9)

    # vpshufb boxes
    p.rrect(260, 38, 128, 25, r=3.5, fill=GREEN_BG, stroke=GREEN, lw=0.85)
    p.text(324, 52, "vpshufb(lut_b2, idx0)", size=7.1, bold=True, color=GREEN, align="center")
    p.text(324, 42, "reads h0 (bit 2), ignores h1", size=6.6, color=DARK, align="center")

    p.rrect(402, 38, 130, 25, r=3.5, fill=GREEN_BG, stroke=GREEN, lw=0.85)
    p.text(467, 52, "vpshufb(lut_b3, idx1)", size=7.1, bold=True, color=GREEN, align="center")
    p.text(467, 42, "reads h1 (bit 3), ignores h0", size=6.6, color=DARK, align="center")

    p.arrow(324, 77, 324, 63.5, color=BLUE, lw=0.9)
    p.arrow(467, 77, 467, 63.5, color=BLUE, lw=0.9)

    # Bottom vpdpbusd
    p.rrect(272, 6, 248, 20, r=3.5, fill=LIGHT, stroke=NAVY, lw=0.9)
    p.text(396, 13, "vpdpbusd(acc[t], w, {1to16} x32[t]) -> 16 rows, 0 hadd, 0-ULP", size=7.0, bold=True, color=NAVY, align="center")
    p.arrow(324, 38, 355, 26.5, color=GREEN, lw=0.9)
    p.arrow(467, 38, 435, 26.5, color=GREEN, lw=0.9)

    p.save(OUT / "fig1_q3t_datapath.pdf")


def make_fig2():
    """Fig 2: 64-Expert Cold Microbenchmark (Q3T vs Q4T) + Lane-Aliasing Ablation."""
    p = VectorPDF(540, 195)
    # Left panel: x0=42..330, y0=38..172
    lx0, lx1, ly0, ly1 = 44.0, 330.0, 36.0, 168.0
    p.text((lx0 + lx1) / 2, 181, "(a) 64 Cold MoE Experts [512x2048] (AVX-512 VNNI, 16T)", size=8.4, bold=True, color=NAVY, align="center")
    p.text(13, (ly0 + ly1) / 2, "Throughput (GOPS)", size=7.8, bold=True, color=DARK, align="center", rotate=90)

    ymax = 4400.0
    for g in [0, 1000, 2000, 3000, 4000]:
        yy = ly0 + (g / ymax) * (ly1 - ly0)
        p.line(lx0, yy, lx1, yy, color=GRID if g > 0 else DARK, lw=0.6 if g > 0 else 0.8, dash="2 2" if g > 0 else None)
        p.text(lx0 - 4, yy - 2.5, f"{g}", size=7.0, color=SLATE, align="right")
    p.line(lx0, ly0, lx0, ly1, color=DARK, lw=0.8)

    nbs = [("nb=1", "Decode"), ("nb=5", "MTP G4"), ("nb=7", "MTP G6"), ("nb=16", "Short PP"), ("nb=64", "Prefill")]
    q4t = [845.7, 1319.5, 1490.4, 2745.5, 3596.8]
    q3t = [873.7, 1509.0, 2242.1, 3006.9, 3761.4]
    step = (lx1 - lx0) / len(nbs)
    bw = 18.0
    for i, ((l1, l2), v4, v3) in enumerate(zip(nbs, q4t, q3t)):
        cx = lx0 + (i + 0.5) * step
        h4 = (v4 / ymax) * (ly1 - ly0)
        h3 = (v3 / ymax) * (ly1 - ly0)
        p.rect(cx - bw - 1.5, ly0, bw, h4, fill=GRAY, stroke=NAVY, lw=0.6)
        p.rect(cx + 1.5,      ly0, bw, h3, fill=TEAL, stroke=NAVY, lw=0.6)
        spd = v3 / v4
        p.text(cx + 1.5 + bw/2, ly0 + h3 + 3.5, f"{spd:.2f}x", size=7.1, bold=True, color=TEAL if spd >= 1.1 else NAVY, align="center")
        p.text(cx, ly0 - 11, l1, size=7.3, bold=True, color=DARK, align="center")
        p.text(cx, ly0 - 20, l2, size=6.6, color=SLATE, align="center")

    # Legend left
    p.rect(lx0 + 6, ly1 - 24, 128, 22, fill=WHITE, stroke=GRID, lw=0.6)
    p.rect(lx0 + 10, ly1 - 11, 8, 6, fill=GRAY, stroke=NAVY, lw=0.5)
    p.text(lx0 + 22, ly1 - 10.5, "Q4T (4.50 bpw, 37.8 MB)", size=6.7, color=DARK)
    p.rect(lx0 + 10, ly1 - 21, 8, 6, fill=TEAL, stroke=NAVY, lw=0.5)
    p.text(lx0 + 22, ly1 - 20.5, "Q3T (3.50 bpw, 29.4 MB)", size=6.7, bold=True, color=NAVY)

    # Right panel: Lane-aliasing ablation
    rx0, rx1, ry0, ry1 = 378.0, 530.0, 36.0, 168.0
    p.text((rx0 + rx1) / 2, 181, "(b) Zero-Spill Lane Aliasing", size=8.4, bold=True, color=NAVY, align="center")
    rmax = 2700.0
    for g in [0, 500, 1000, 1500, 2000, 2500]:
        yy = ry0 + (g / rmax) * (ry1 - ry0)
        p.line(rx0, yy, rx1, yy, color=GRID if g > 0 else DARK, lw=0.6 if g > 0 else 0.8, dash="2 2" if g > 0 else None)
        p.text(rx0 - 4, yy - 2.5, f"{g}", size=7.0, color=SLATE, align="right")
    p.line(rx0, ry0, rx0, ry1, color=DARK, lw=0.8)

    cats = [("nb=5", "MTP G4"), ("nb=7", "MTP G6")]
    v_var = [1066.1, 1391.8]
    v_ali = [1509.0, 2242.1]
    rstep = (rx1 - rx0) / 2.0
    bw2 = 22.0
    for i, ((l1, l2), a, b) in enumerate(zip(cats, v_var, v_ali)):
        cx = rx0 + (i + 0.5) * rstep
        ha = (a / rmax) * (ry1 - ry0)
        hb = (b / rmax) * (ry1 - ry0)
        p.rect(cx - bw2 - 2, ry0, bw2, ha, fill=RED_BG, stroke=CORAL, lw=0.7)
        p.rect(cx + 2,       ry0, bw2, hb, fill=BLUE,   stroke=NAVY, lw=0.7)
        gain = (b / a - 1.0) * 100.0
        p.text(cx + 2 + bw2/2, ry0 + hb + 3.5, f"+{gain:.0f}%", size=7.4, bold=True, color=BLUE, align="center")
        p.text(cx, ry0 - 11, l1, size=7.3, bold=True, color=DARK, align="center")
        p.text(cx, ry0 - 20, l2, size=6.6, color=SLATE, align="center")

    p.rect(rx0 + 5, ry1 - 24, 108, 22, fill=WHITE, stroke=GRID, lw=0.6)
    p.rect(rx0 + 9, ry1 - 11, 8, 6, fill=RED_BG, stroke=CORAL, lw=0.6)
    p.text(rx0 + 21, ry1 - 10.5, "Runtime bn (spills)", size=6.6, color=DARK)
    p.rect(rx0 + 9, ry1 - 21, 8, 6, fill=BLUE, stroke=NAVY, lw=0.6)
    p.text(rx0 + 21, ry1 - 20.5, "Aliased BN=8 (0 spill)", size=6.6, bold=True, color=NAVY)

    p.save(OUT / "fig2_microbench_q3t_vs_q4t.pdf")


def make_fig3():
    """Fig 3: (a) Quality Pareto Curve (PPL vs KL) and (b) Live End-to-End Qwen4-35B-A3B."""
    p = VectorPDF(540, 205)

    # Left panel: KL (0..0.23) vs dPPL% (-3..13)
    lx0, lx1, ly0, ly1 = 44.0, 258.0, 38.0, 178.0
    p.text((lx0 + lx1) / 2, 191, "(a) Quality Pareto: Adaptive Pruning & Q3T", size=8.4, bold=True, color=NAVY, align="center")
    p.text((lx0 + lx1) / 2, 11, "Mean KL Divergence vs UD-IQ4_XS (nats)", size=7.4, color=DARK, align="center")
    p.text(13, (ly0 + ly1) / 2, "dPPL (%)", size=7.8, bold=True, color=DARK, align="center", rotate=90)

    xmin, xmax = -0.008, 0.23
    ymin, ymax = -3.5, 13.0
    def mx(v): return lx0 + (v - xmin) / (xmax - xmin) * (lx1 - lx0)
    def my(v): return ly0 + (v - ymin) / (ymax - ymin) * (ly1 - ly0)

    for xv in [0.0, 0.05, 0.10, 0.15, 0.20]:
        xx = mx(xv)
        p.line(xx, ly0, xx, ly1, color=GRID, lw=0.5, dash="2 2")
        p.text(xx, ly0 - 10, f"{xv:.2f}", size=6.8, color=SLATE, align="center")
    for yv in [-2, 0, 2, 4, 6, 8, 10, 12]:
        yy = my(yv)
        p.line(lx0, yy, lx1, yy, color=SLATE if yv == 0 else GRID, lw=0.7 if yv == 0 else 0.5, dash="2 2")
        p.text(lx0 - 4, yy - 2.5, f"{yv:+d}%", size=6.8, color=SLATE, align="right")
    p.rect(lx0, ly0, lx1 - lx0, ly1 - ly0, stroke=DARK, lw=0.75)

    # Adaptive --moe-mass curve
    mass_pts = [(0.0000, 0.00), (0.0188, -1.27), (0.0288, 0.51), (0.0496, -0.05), (0.0729, 3.87), (0.1164, 4.74)]
    for i in range(len(mass_pts) - 1):
        p.line(mx(mass_pts[i][0]), my(mass_pts[i][1]), mx(mass_pts[i+1][0]), my(mass_pts[i+1][1]), color=TEAL, lw=1.4)
    for xv, yv in mass_pts:
        p.circle(mx(xv), my(yv), 2.8, fill=TEAL, stroke=WHITE, lw=0.5)
    p.text(mx(0.0496) + 2, my(-0.05) - 13, "m=0.88 (-0.05%)", size=6.7, bold=True, color=TEAL, align="center")

    # Static --moe-k curve
    stat_pts = [(0.0000, 0.00), (0.1303, 4.50), (0.2045, 9.01)]
    for i in range(len(stat_pts) - 1):
        p.line(mx(stat_pts[i][0]), my(stat_pts[i][1]), mx(stat_pts[i+1][0]), my(stat_pts[i+1][1]), color=CORAL, lw=1.2, dash="3 2")
    for xv, yv in stat_pts[1:]:
        p.rect(mx(xv) - 2.6, my(yv) - 2.6, 5.2, 5.2, fill=CORAL, stroke=WHITE, lw=0.5)
    p.text(mx(0.1303) + 6, my(4.50) - 2, "K=6 (+4.5%)", size=6.6, color=CORAL)
    p.text(mx(0.2045) - 2, my(9.01) - 11, "K=5 (+9.0%)", size=6.6, color=CORAL, align="right")
    p.text(mx(0.185), my(11.6), "K=4: +33.8% (off-scale)", size=6.5, bold=True, color=CORAL, align="center")

    # Q3T & Q3T+m=0.92
    p.diamond(mx(0.0985), my(3.25), 4.2, fill=BLUE, stroke=NAVY, lw=0.6)
    p.text(mx(0.0985) - 4, my(3.25) - 10, "Q3T (+3.25%)", size=6.7, bold=True, color=BLUE, align="center")
    p.diamond(mx(0.1085), my(3.17), 3.6, fill=AMBER, stroke=DARK, lw=0.5)

    # Legend left
    p.rect(lx0 + 4, ly1 - 42, 118, 39, fill=WHITE, stroke=GRID, lw=0.6)
    p.circle(lx0 + 11, ly1 - 9, 2.5, fill=TEAL)
    p.text(lx0 + 18, ly1 - 11.5, "Adaptive --moe-mass", size=6.4, color=DARK)
    p.rect(lx0 + 8.5, ly1 - 21, 5, 5, fill=CORAL)
    p.text(lx0 + 18, ly1 - 20.5, "Static --moe-k", size=6.4, color=DARK)
    p.diamond(lx0 + 11, ly1 - 28, 3.0, fill=BLUE)
    p.text(lx0 + 18, ly1 - 29.5, "Q3T (3.50 bpw, K=8)", size=6.4, bold=True, color=NAVY)
    p.diamond(lx0 + 11, ly1 - 37, 2.8, fill=AMBER)
    p.text(lx0 + 18, ly1 - 38.5, "Q3T + --moe-mass 0.92", size=6.4, color=DARK)

    # Right panel: Live Qwen4-35B-A3B End-to-End grouped bars
    rx0, rx1, ry0, ry1 = 300.0, 532.0, 38.0, 178.0
    p.text((rx0 + rx1) / 2, 191, "(b) Live Qwen4-35B-A3B (16T Zen 4, 30 GiB)", size=8.4, bold=True, color=NAVY, align="center")
    p.text(274, (ry0 + ry1) / 2, "tok/s  |  x10 PP  |  GiB", size=7.4, bold=True, color=DARK, align="center", rotate=90)

    rmax = 68.0
    for g in [0, 15, 30, 45, 60]:
        yy = ry0 + (g / rmax) * (ry1 - ry0)
        p.line(rx0, yy, rx1, yy, color=GRID if g > 0 else DARK, lw=0.6 if g > 0 else 0.8, dash="2 2" if g > 0 else None)
        p.text(rx0 - 4, yy - 2.5, f"{g}", size=6.8, color=SLATE, align="right")
    p.line(rx0, ry0, rx0, ry1, color=DARK, lw=0.8)

    cfgs = [
        ("v0.12", "IQ4_XS rp", 41.8, 45.84, 19.93),
        ("v0.13", "IQ4_XS rp", 45.4, 54.44, 19.93),
        ("v0.13", "Q3T mmap",  42.5, 27.47, 11.31),
        ("v0.13", "Q3T rp",    49.7, 56.44, 11.89),
    ]
    rstep = (rx1 - rx0) / len(cfgs)
    bw = 13.5
    for i, (l1, l2, tg, pp10, rss) in enumerate(cfgs):
        cx = rx0 + (i + 0.5) * rstep
        h1 = (tg / rmax) * (ry1 - ry0)
        h2 = (pp10 / rmax) * (ry1 - ry0)
        h3 = (rss / rmax) * (ry1 - ry0)
        p.rect(cx - 1.5 * bw - 1.5, ry0, bw, h1, fill=BLUE,  stroke=NAVY, lw=0.55)
        p.rect(cx - 0.5 * bw,       ry0, bw, h2, fill=TEAL,  stroke=NAVY, lw=0.55)
        p.rect(cx + 0.5 * bw + 1.5, ry0, bw, h3, fill=AMBER, stroke=NAVY, lw=0.55)
        p.text(cx - bw - 1.5, ry0 + h1 + 2.5, f"{tg:.1f}", size=6.2, bold=True, color=BLUE, align="center")
        p.text(cx,            ry0 + h2 + 2.5, f"{pp10*10:.0f}", size=6.1, color=TEAL, align="center")
        p.text(cx + bw + 1.5, ry0 + h3 + 2.5, f"{rss:.1f}G", size=6.0, color=AMBER, align="center")
        p.text(cx, ry0 - 11, l1, size=7.1, bold=True, color=DARK, align="center")
        p.text(cx, ry0 - 20, l2, size=6.6, color=SLATE, align="center")

    # Legend right
    p.rect(rx0 + 4, ry1 - 24, 224, 21, fill=WHITE, stroke=GRID, lw=0.6)
    p.rect(rx0 + 8,   ry1 - 16, 7, 6, fill=BLUE,  stroke=NAVY, lw=0.5)
    p.text(rx0 + 18,  ry1 - 15.5, "MTP-G4 (tok/s)", size=6.3, bold=True, color=NAVY)
    p.rect(rx0 + 78,  ry1 - 16, 7, 6, fill=TEAL,  stroke=NAVY, lw=0.5)
    p.text(rx0 + 88,  ry1 - 15.5, "PP580/10", size=6.3, color=DARK)
    p.rect(rx0 + 132, ry1 - 16, 7, 6, fill=AMBER, stroke=NAVY, lw=0.5)
    p.text(rx0 + 142, ry1 - 15.5, "RSS GiB (lower=better)", size=6.3, color=DARK)

    p.save(OUT / "fig3_quality_and_e2e.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 vector PDF figures in figs/")
