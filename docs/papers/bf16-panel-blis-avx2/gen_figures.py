#!/usr/bin/env python3
"""Generate pure native vector PDF 1.4 publication figures for the BF16 Panel Repacking & Shared-X BLIS paper.
Zero external dependencies (stdlib Python only); infinite-resolution vector PDFs with Type-1 Helvetica fonts.
"""
from __future__ import annotations
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

NAVY    = (0.10, 0.27, 0.55)
TEAL    = (0.08, 0.54, 0.50)
AMBER   = (0.85, 0.48, 0.08)
CORAL   = (0.78, 0.24, 0.22)
SLATE   = (0.36, 0.40, 0.46)
LIGHT   = (0.94, 0.96, 0.98)
GRID    = (0.86, 0.88, 0.90)
DARK    = (0.12, 0.14, 0.18)
WHITE   = (1.00, 1.00, 1.00)
BLUE_BG = (0.90, 0.94, 0.99)
TEAL_BG = (0.89, 0.97, 0.95)
AMB_BG  = (0.99, 0.95, 0.88)
RED_BG  = (0.99, 0.92, 0.92)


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
        out.extend(
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1")
        )
        path.write_bytes(out)


def make_fig1():
    """Mixed-Precision Paradox: NemoChonk-Nano-95B MXFP4 baseline latency share on Zen 2 (EPYC 7502P)."""
    pdf = VectorPDF(490, 178)
    pdf.text(245, 164, "The Mixed-Precision Paradox in NemoChonk-Nano-95B MXFP4 (Zen 2 EPYC 7502P, v0.11 Baseline)",
             size=9.0, bold=True, align="center", color=DARK)

    # Stacked horizontal bars: Weights, Prefill (nb=512, 4,888 ms), Decode (nb=1, 114 ms)
    rows = [
        ("Model Weights (55.8 GiB)", [
            ("MXFP4 MoE (~82%)", 82.0, TEAL),
            ("BF16 (~18%)", 18.0, CORAL),
        ]),
        ("Prefill Latency (4,888 ms/chunk)", [
            ("BF16 Projections (70.0%)", 70.0, CORAL),
            ("MXFP4 MoE (16.5%)", 16.5, TEAL),
            ("MQA/GDP/DSA (13.5%)", 13.5, AMBER),
        ]),
        ("Decode Latency (114 ms/tok)", [
            ("BF16 GEMV + Head (75.0%)", 75.0, CORAL),
            ("MXFP4 MoE (10.0%)", 10.0, TEAL),
            ("Attn/Rec (15.0%)", 15.0, AMBER),
        ]),
    ]

    x0, bar_w, bar_h = 148.0, 324.0, 26.0
    ys = [118.0, 76.0, 34.0]
    for (label, segs), y in zip(rows, ys):
        pdf.text(x0 - 8, y + 9.5, label, size=7.6, bold=True, align="right", color=DARK)
        cx = x0
        for s_lbl, pct, col in segs:
            sw = bar_w * (pct / 100.0)
            pdf.rect(cx, y, sw, bar_h, fill=col, stroke=WHITE, lw=1.0)
            if sw >= 56:
                pdf.text(cx + sw / 2.0, y + 9.5, s_lbl, size=6.9, bold=True, align="center", color=WHITE)
            else:
                pdf.text(cx + sw / 2.0, y + 9.5, f"{pct:.0f}%", size=6.6, bold=True, align="center", color=WHITE)
            cx += sw

    # Legend at bottom
    leg = [
        ("BF16 Dense Projections (dominant bottleneck!)", CORAL, 36.0),
        ("4-bit MXFP4 Routed Experts", TEAL, 232.0),
        ("MQA + GDP + DSA Indexer", AMBER, 360.0),
    ]
    for lbl, col, lx in leg:
        pdf.rect(lx, 10.0, 9.0, 9.0, fill=col)
        pdf.text(lx + 13.0, 11.5, lbl, size=7.0, color=SLATE)

    pdf.save(OUT / "fig1_mixed_precision_wall.pdf")


def make_fig2():
    """Lossless [M/16][K][16] BF16 Panel + Shared BLIS X + Zen 2 32 KiB L1d Residency Budget."""
    pdf = VectorPDF(490, 204)
    pdf.text(245, 190, "Lossless 16-Row BF16 Panel Layout, Shared BLIS X Packing, and Zen 2 L1d Budget (28 / 32 KiB)",
             size=8.6, bold=True, align="center", color=DARK)

    # Left: Shared X pre-pack
    pdf.rrect(12, 92, 140, 86, r=4, fill=BLUE_BG, stroke=NAVY, lw=0.9)
    pdf.text(82, 165, "1. Shared BLIS X Pre-Pack", size=7.8, bold=True, align="center", color=NAVY)
    pdf.text(82, 151, "Packed ONCE per shared input:", size=6.9, align="center", color=DARK)
    pdf.text(82, 139, "Sc->cur -> 6x GDP / 5x Attn", size=6.8, align="center", color=SLATE)
    pdf.text(82, 128, "Sc->shortcut -> 2x MoE proj", size=6.8, align="center", color=SLATE)
    pdf.rrect(22, 100, 120, 22, r=2, fill=WHITE, stroke=NAVY, lw=0.6)
    pdf.text(82, 112, "xp[K/256][nb/6][256][6]", size=6.8, bold=True, align="center", color=NAVY)
    pdf.text(82, 103, "AVX2 6x8 transpose, read-only", size=6.2, align="center", color=SLATE)

    # Middle: Lossless BF16 Panel
    pdf.rrect(172, 92, 146, 86, r=4, fill=TEAL_BG, stroke=TEAL, lw=0.9)
    pdf.text(245, 165, "2. Lossless BF16 Panel Repack", size=7.8, bold=True, align="center", color=TEAL)
    pdf.text(245, 151, "Contiguous [M/16][K][16] u16:", size=6.9, align="center", color=DARK)
    pdf.text(245, 139, "0 bytes extra vs raw BF16", size=6.8, align="center", color=SLATE)
    pdf.text(245, 128, "Zero 8-ptr gather / 4K-aliasing", size=6.8, align="center", color=SLATE)
    pdf.rrect(182, 100, 126, 22, r=2, fill=WHITE, stroke=TEAL, lw=0.6)
    pdf.text(245, 112, "vpmovzxwd + vpslld (16 cols)", size=6.8, bold=True, align="center", color=TEAL)
    pdf.text(245, 103, "mmap --repack-cache backed", size=6.2, align="center", color=SLATE)

    # Right: L1d Residency + Micro-kernel
    pdf.rrect(338, 92, 140, 86, r=4, fill=AMB_BG, stroke=AMBER, lw=0.9)
    pdf.text(408, 165, "3. 6x16 FMA Micro-Kernel", size=7.8, bold=True, align="center", color=AMBER)
    pdf.text(408, 151, "15 YMM regs (0 spills on AVX2):", size=6.9, align="center", color=DARK)
    pdf.text(408, 139, "12 acc + 2 W + 1 bcast X", size=6.8, align="center", color=SLATE)
    pdf.text(408, 128, "c = 0..K-1 sequential FMA order", size=6.8, align="center", color=SLATE)
    pdf.rrect(348, 100, 120, 22, r=2, fill=WHITE, stroke=AMBER, lw=0.6)
    pdf.text(408, 112, "0-ULP: nb=1 == nb=4 == nb=512", size=6.6, bold=True, align="center", color=CORAL)
    pdf.text(408, 103, "100% exact plain == MTP", size=6.2, align="center", color=SLATE)

    # Arrows connecting top boxes into bottom L1d bar
    pdf.arrow(82, 92, 140, 74, color=NAVY)
    pdf.arrow(245, 92, 245, 74, color=TEAL)
    pdf.arrow(408, 92, 350, 74, color=AMBER)

    # Bottom: Zen 2 32 KiB L1d Cache Map
    pdf.rrect(12, 14, 466, 60, r=4, fill=LIGHT, stroke=SLATE, lw=0.8)
    pdf.text(245, 62, "Zen 2 Per-Core 32 KiB L1 Data Cache Working Set (MC=16, KC=256, NP_BLK=32 = 192 Tokens)",
             size=7.4, bold=True, align="center", color=DARK)
    bx, by, bw, bh = 26.0, 28.0, 438.0, 24.0
    # 16 KiB wp_buf (50%), 12 KiB c_tile (37.5%), 4 KiB slack (12.5%)
    w1 = bw * (16.0 / 32.0)
    w2 = bw * (12.0 / 32.0)
    w3 = bw - w1 - w2
    pdf.rect(bx, by, w1, bh, fill=TEAL, stroke=WHITE, lw=1.0)
    pdf.text(bx + w1 / 2.0, by + 9.0, "wp_buf[256][16] FP32 = 16 KiB", size=7.2, bold=True, align="center", color=WHITE)
    pdf.rect(bx + w1, by, w2, bh, fill=NAVY, stroke=WHITE, lw=1.0)
    pdf.text(bx + w1 + w2 / 2.0, by + 9.0, "c_tile[32][6x16] = 12 KiB", size=7.2, bold=True, align="center", color=WHITE)
    pdf.rect(bx + w1 + w2, by, w3, bh, fill=GRID, stroke=WHITE, lw=1.0)
    pdf.text(bx + w1 + w2 + w3 / 2.0, by + 9.0, "4 KiB", size=6.8, bold=True, align="center", color=DARK)
    pdf.text(245, 17, "Single strided flush to out[][] after all nkc tiles complete (12x fewer TLB/L1 misses)",
             size=6.7, align="center", color=SLATE)

    pdf.save(OUT / "fig2_panel_l1_architecture.pdf")


def make_fig3():
    """Measured Throughput: Zen 2 NemoChonk-Nano-95B End-to-End + Isolated 1T AVX2 Scaling."""
    pdf = VectorPDF(490, 188)
    pdf.text(245, 174, "Measured Throughput Gains: 32-Core Zen 2 End-to-End (Left) & Isolated 1T AVX2 Kernel (Right)",
             size=8.6, bold=True, align="center", color=DARK)

    # Left panel: End-to-end NemoChonk-Nano-95B on EPYC 7502P (tok/s)
    lx0, ly0, lw, lh = 40.0, 34.0, 205.0, 122.0
    pdf.rect(lx0, ly0, lw, lh, fill=LIGHT, stroke=GRID, lw=0.6)
    pdf.text(lx0 + lw / 2, ly0 + lh + 5, "EPYC 7502P (32C Zen 2, tok/s)", size=7.5, bold=True, align="center", color=DARK)

    ymax_l = 200.0
    for tick in (0, 50, 100, 150, 200):
        ty = ly0 + lh * (tick / ymax_l)
        pdf.line(lx0, ty, lx0 + lw, ty, color=GRID, lw=0.4)
        pdf.text(lx0 - 4, ty - 2.5, str(tick), size=6.5, align="right", color=SLATE)

    groups_l = [
        ("PP4164", 107.8, 176.6, "+63.8%"),
        ("PP16384", 104.5, 171.0, "+63.6%"),
        ("TG128 MTP", 16.3, 20.1, "+23.3%"),
    ]
    gw = lw / len(groups_l)
    bw = 20.0
    for i, (lbl, v0, v1, delta) in enumerate(groups_l):
        cx = lx0 + gw * (i + 0.5)
        h0 = lh * (v0 / ymax_l)
        h1 = lh * (v1 / ymax_l)
        pdf.rect(cx - bw - 1.5, ly0, bw, h0, fill=SLATE)
        pdf.rect(cx + 1.5, ly0, bw, h1, fill=TEAL)
        pdf.text(cx - bw / 2 - 1.5, ly0 + h0 + 3, f"{v0:.1f}", size=6.3, align="center", color=SLATE)
        pdf.text(cx + bw / 2 + 1.5, ly0 + h1 + 3, f"{v1:.1f}", size=6.5, bold=True, align="center", color=TEAL)
        pdf.text(cx + bw / 2 + 1.5, ly0 + h1 + 11, delta, size=6.1, bold=True, align="center", color=CORAL)
        pdf.text(cx, ly0 - 10, lbl, size=6.9, bold=True, align="center", color=DARK)

    # Right panel: Isolated 1T AVX2 BF16 GEMM (M=K=3072, GFLOP/s)
    rx0, ry0, rw, rh = 285.0, 34.0, 193.0, 122.0
    pdf.rect(rx0, ry0, rw, rh, fill=LIGHT, stroke=GRID, lw=0.6)
    pdf.text(rx0 + rw / 2, ry0 + rh + 5, "1T AVX2 BF16 GEMM (M=K=3072, GFLOP/s)", size=7.5, bold=True, align="center", color=DARK)

    ymax_r = 120.0
    for tick in (0, 30, 60, 90, 120):
        ty = ry0 + rh * (tick / ymax_r)
        pdf.line(rx0, ty, rx0 + rw, ty, color=GRID, lw=0.4)
        pdf.text(rx0 - 4, ty - 2.5, str(tick), size=6.5, align="right", color=SLATE)

    groups_r = [
        ("nb=1", 22.92, 26.06, "1.14x"),
        ("nb=64", 70.73, 92.07, "1.30x"),
        ("nb=512", 76.80, 100.40, "1.31x"),
    ]
    gw_r = rw / len(groups_r)
    for i, (lbl, v0, v1, mult) in enumerate(groups_r):
        cx = rx0 + gw_r * (i + 0.5)
        h0 = rh * (v0 / ymax_r)
        h1 = rh * (v1 / ymax_r)
        pdf.rect(cx - bw - 1.5, ry0, bw, h0, fill=SLATE)
        pdf.rect(cx + 1.5, ry0, bw, h1, fill=NAVY)
        pdf.text(cx - bw / 2 - 1.5, ry0 + h0 + 3, f"{v0:.1f}", size=6.3, align="center", color=SLATE)
        pdf.text(cx + bw / 2 + 1.5, ry0 + h1 + 3, f"{v1:.1f}", size=6.5, bold=True, align="center", color=NAVY)
        pdf.text(cx + bw / 2 + 1.5, ry0 + h1 + 11, mult, size=6.1, bold=True, align="center", color=CORAL)
        pdf.text(cx, ry0 - 10, lbl, size=6.9, bold=True, align="center", color=DARK)

    # Legend
    pdf.rect(92, 8, 9, 8, fill=SLATE)
    pdf.text(105, 9.5, "Row-Major Baseline (v0.10/v0.11)", size=6.9, color=DARK)
    pdf.rect(245, 8, 9, 8, fill=TEAL)
    pdf.text(258, 9.5, "v0.12 End-to-End (Zen 2)", size=6.9, color=DARK)
    pdf.rect(368, 8, 9, 8, fill=NAVY)
    pdf.text(381, 9.5, "Panel + Shared-X (1T)", size=6.9, color=DARK)

    pdf.save(OUT / "fig3_end_to_end_zen2.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 figures in", OUT)
