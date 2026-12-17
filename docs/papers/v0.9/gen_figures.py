#!/usr/bin/env python3
"""Generate pure native vector PDF 1.4 publication figures for the Gwenedeg v0.9 paper.
Zero external dependencies (stdlib Python only); produces infinite-resolution PDF figures
with embedded standard Type-1 Helvetica fonts suitable for direct \\includegraphics in pdflatex.
"""
from __future__ import annotations
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class VectorPDF:
    """Minimal native PDF 1.4 vector canvas (points, origin bottom-left)."""
    def __init__(self, width: float, height: float):
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def _rgb(self, c: tuple[float, float, float]) -> str:
        return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"

    def rect(self, x: float, y: float, w: float, h: float,
             fill: tuple[float, float, float] | None = None,
             stroke: tuple[float, float, float] | None = None,
             lw: float = 0.7):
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
              fill: tuple[float, float, float] | None = None,
              stroke: tuple[float, float, float] | None = None,
              lw: float = 0.7):
        r = min(r, w / 2, h / 2)
        k = 0.5522847498 * r
        self.ops.append("q")
        if fill is not None:
            self.ops.append(f"{self._rgb(fill)} rg")
        if stroke is not None:
            self.ops.append(f"{self._rgb(stroke)} RG {lw:.2f} w")
        p = [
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
        ]
        self.ops.extend(p)
        if fill is not None and stroke is not None:
            self.ops.append("B")
        elif fill is not None:
            self.ops.append("f")
        elif stroke is not None:
            self.ops.append("S")
        self.ops.append("Q")

    def line(self, x1: float, y1: float, x2: float, y2: float,
             color: tuple[float, float, float] = (0.2, 0.2, 0.2),
             lw: float = 0.7, dash: str | None = None):
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} RG {lw:.2f} w")
        if dash:
            self.ops.append(f"[{dash}] 0 d")
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.ops.append("Q")

    def polyline(self, pts: list[tuple[float, float]],
                 color: tuple[float, float, float], lw: float = 1.4, dash: str | None = None):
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

    def circle(self, cx: float, cy: float, r: float,
               fill: tuple[float, float, float] | None = None,
               stroke: tuple[float, float, float] | None = None, lw: float = 0.8):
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
              color: tuple[float, float, float] = (0.2, 0.2, 0.2), lw: float = 0.9, head: float = 4.0):
        import math
        self.line(x1, y1, x2, y2, color=color, lw=lw)
        ang = math.atan2(y2 - y1, x2 - x1)
        a1 = ang + 2.65
        a2 = ang - 2.65
        p1 = (x2 + head * math.cos(a1), y2 + head * math.sin(a1))
        p2 = (x2 + head * math.cos(a2), y2 + head * math.sin(a2))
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
             bold: bool = False, color: tuple[float, float, float] = (0.1, 0.1, 0.1),
             align: str = "left", rotate: float = 0.0):
        font = "F2" if bold else "F1"
        tw = self._approx_width(s, size, bold)
        dx = 0.0
        if align == "center":
            dx = -tw / 2.0
        elif align == "right":
            dx = -tw
        self.ops.append("q")
        self.ops.append(f"{self._rgb(color)} rg")
        if rotate != 0.0:
            import math
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.ops.append(f"1 0 0 1 {x:.2f} {y:.2f} cm {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} 0 0 cm")
            self.ops.append(f"BT /{font} {size:.2f} Tf {dx:.2f} 0 Td ({_esc(s)}) Tj ET")
        else:
            self.ops.append(f"BT /{font} {size:.2f} Tf {x + dx:.2f} {y:.2f} Td ({_esc(s)}) Tj ET")
        self.ops.append("Q")

    def save(self, path: Path):
        stream = "\n".join(self.ops).encode("latin1")
        objs: list[bytes] = []
        objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
        objs.append(
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n".encode("latin1")
        )
        objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n")
        objs.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n")
        objs.append(
            f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1") + stream + b"\nendstream\nendobj\n"
        )
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
        out.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin1")
        )
        path.write_bytes(out)


# Publication color palette (colorblind-safe Okabe-Ito inspired)
C_INK   = (0.12, 0.14, 0.18)
C_MUTED = (0.42, 0.45, 0.50)
C_GRID  = (0.86, 0.88, 0.90)
C_BG    = (0.97, 0.98, 0.99)
C_BLUE  = (0.11, 0.36, 0.68)   # Gwenedeg v0.9 12T
C_TEAL  = (0.06, 0.56, 0.52)   # Gwenedeg v0.9 Peak (14T/16T)
C_SLATE = (0.56, 0.65, 0.78)   # Gwenedeg v0.6
C_GRAY  = (0.68, 0.68, 0.70)   # ik_llama.cpp
C_ORNG  = (0.85, 0.42, 0.12)   # Accent / AVX2 / Alert
C_RED   = (0.76, 0.20, 0.20)   # Naive / OOM
C_LBLUE = (0.91, 0.95, 0.99)
C_LRED  = (0.99, 0.93, 0.93)
C_LTEAL = (0.91, 0.98, 0.96)


def make_fig1_zen4_head2head():
    """Two-panel vector bar chart: (a) Prefill (pp504, pp2400 QSA), (b) Decode (tg128 plain, tg128 128K MTP)."""
    pdf = VectorPDF(480, 195)
    # Legend at top
    legend = [
        (C_GRAY,  "ik_llama.cpp (-rtr 0, 12T)"),
        (C_SLATE, "Gwenedeg v0.6 (12T)"),
        (C_BLUE,  "Gwenedeg v0.9 (12T)"),
        (C_TEAL,  "Gwenedeg v0.9 (14T / 16T -b 2048)"),
    ]
    lx = 18
    ly = 182
    for col, lbl in legend:
        pdf.rect(lx, ly - 1.5, 8, 6.5, fill=col)
        pdf.text(lx + 11, ly, lbl, size=6.6, color=C_INK)
        lx += 116 if "Peak" not in lbl and "14T" not in lbl else 140

    def draw_panel(x0, y0, pw, ph, title, ymax, yticks, groups):
        pdf.text(x0 + pw / 2, y0 + ph + 8, title, size=8.0, bold=True, align="center", color=C_INK)
        pdf.rect(x0, y0, pw, ph, fill=(1, 1, 1), stroke=(0.75, 0.77, 0.80), lw=0.6)
        for yt in yticks:
            yy = y0 + ph * (yt / ymax)
            if yt > 0:
                pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5, dash="2 2")
            pdf.text(x0 - 4, yy - 2.5, str(yt), size=6.5, align="right", color=C_MUTED)
        pdf.text(x0 - 24, y0 + ph / 2, "tok/s", size=7.0, align="center", color=C_MUTED, rotate=90)
        ng = len(groups)
        gw = pw / ng
        for gi, (glabel, bars) in enumerate(groups):
            cx = x0 + (gi + 0.5) * gw
            pdf.text(cx, y0 - 11, glabel, size=7.0, bold=True, align="center", color=C_INK)
            nb = len(bars)
            bw = 17.5
            gap = 3.0
            totw = nb * bw + (nb - 1) * gap
            bx0 = cx - totw / 2
            for bi, (val, col, vstr) in enumerate(bars):
                bx = bx0 + bi * (bw + gap)
                if val is None:
                    pdf.text(bx + bw / 2, y0 + 5, "n/a", size=5.8, align="center", color=C_MUTED)
                    continue
                bh = ph * (val / ymax)
                pdf.rect(bx, y0, bw, bh, fill=col)
                pdf.text(bx + bw / 2, y0 + bh + 2.5, vstr, size=6.0, bold=(col in (C_BLUE, C_TEAL)),
                         align="center", color=C_INK)

    # Panel (a) Prefill
    draw_panel(
        x0=36, y0=24, pw=204, ph=132,
        title="(a) Prompt Processing (Prefill, Qwen4-35B UD-IQ4_XS)",
        ymax=620, yticks=[0, 150, 300, 450, 600],
        groups=[
            ("pp504 (Dense)", [
                (236.3, C_GRAY,  "236"),
                (305.8, C_SLATE, "306"),
                (437.8, C_BLUE,  "438"),
                (481.5, C_TEAL,  "482"),
            ]),
            ("pp2400 / pp4800 (QSA)", [
                (370.1, C_GRAY,  "370"),
                (246.0, C_SLATE, "246"),
                (497.4, C_BLUE,  "497"),
                (564.0, C_TEAL,  "564"),
            ]),
        ],
    )

    # Panel (b) Decode
    draw_panel(
        x0=270, y0=24, pw=204, ph=132,
        title="(b) Token Generation (Decode, 128K Context)",
        ymax=72, yticks=[0, 15, 30, 45, 60],
        groups=[
            ("tg128 (Plain)", [
                (35.7, C_GRAY,  "35.7"),
                (34.2, C_SLATE, "34.2"),
                (41.2, C_BLUE,  "41.2"),
                (42.7, C_TEAL,  "42.7"),
            ]),
            ("tg128 (128K MTP3)", [
                (None,  C_GRAY,  ""),
                (34.2,  C_SLATE, "34.2"),
                (55.0,  C_BLUE,  "55.0"),
                (64.0,  C_TEAL,  "64.0"),
            ]),
        ],
    )

    pdf.text(240, 4, "Note: ik_llama.cpp with -rtr 1 OOM-killed on this 30 GiB RAM Zen 4 host; Gwenedeg MTP is 100% bit-exact with plain.",
             size=6.0, align="center", color=C_MUTED)
    pdf.save(OUT / "fig1_zen4_head2head.pdf")


def make_fig2_ssm_rollback():
    """Architecture diagram comparing Naive SSM checkpointing vs. Zero-Copy q4e_rb rollback."""
    pdf = VectorPDF(480, 178)

    # Top box: Naive Verify Checkpointing
    pdf.rrect(8, 96, 464, 74, r=4, fill=C_LRED, stroke=C_RED, lw=0.7)
    pdf.text(16, 158, "(a) Naive Speculative Verify Checkpointing (30 DeltaNet layers, k = 3 drafts)",
             size=7.6, bold=True, color=C_RED)

    # Verify pass rows
    steps = ["Row 0: t", "Row 1: d1", "Row 2: d2", "Row 3: d3"]
    for i, st in enumerate(steps):
        bx = 16 + i * 74
        pdf.rrect(bx, 134, 62, 17, r=2.5, fill=(1, 1, 1), stroke=C_INK, lw=0.6)
        pdf.text(bx + 31, 140, st, size=6.6, bold=True, align="center", color=C_INK)
        if i < 3:
            pdf.arrow(bx + 62, 142.5, bx + 74, 142.5, color=C_INK, lw=0.7, head=3.2)
            # Full state snapshot arrow downward
            pdf.arrow(bx + 31, 134, bx + 31, 121, color=C_RED, lw=0.8, head=3.2)
            pdf.rrect(bx - 1, 102, 64, 18, r=2, fill=(1, 0.87, 0.87), stroke=C_RED, lw=0.6)
            pdf.text(bx + 31, 112, f"Write S(P+{i+1})", size=6.0, bold=True, align="center", color=C_RED)
            pdf.text(bx + 31, 105, "62.9 MiB DRAM", size=5.5, align="center", color=C_RED)

    # Summary callout right side
    pdf.rrect(318, 102, 146, 49, r=3, fill=(1, 1, 1), stroke=C_RED, lw=0.6)
    pdf.text(391, 140, "Cost per verify pass:", size=6.6, bold=True, align="center", color=C_RED)
    pdf.text(391, 130, "3 x 62.9 = 188.7 MiB writes", size=6.3, align="center", color=C_INK)
    pdf.text(391, 120, "+ 62.9 MiB memcpy on rollback", size=6.3, align="center", color=C_INK)
    pdf.text(391, 108, "Breaks 1-pass DeltaNet fusion", size=6.0, bold=True, align="center", color=C_RED)

    # Bottom box: Gwenedeg Zero-Copy q4e_rb
    pdf.rrect(8, 8, 464, 80, r=4, fill=C_LTEAL, stroke=C_TEAL, lw=0.8)
    pdf.text(16, 76, "(b) Gwenedeg Zero-Copy q4e_rb Rollback + Selective Replay (0-ULP Bit-Exact)",
             size=7.6, bold=True, color=C_TEAL)

    for i, st in enumerate(steps):
        bx = 16 + i * 74
        pdf.rrect(bx, 52, 62, 17, r=2.5, fill=(1, 1, 1), stroke=C_INK, lw=0.6)
        pdf.text(bx + 31, 58, st, size=6.6, bold=True, align="center", color=C_INK)
        if i < 3:
            pdf.arrow(bx + 62, 60.5, bx + 74, 60.5, color=C_INK, lw=0.7, head=3.2)
        if i == 0:
            pdf.arrow(bx + 31, 52, bx + 31, 39, color=C_BLUE, lw=0.8, head=3.2)
            pdf.rrect(bx - 1, 15, 64, 23, r=2, fill=C_LBLUE, stroke=C_BLUE, lw=0.7)
            pdf.text(bx + 31, 29, "Snapshot S(P+1)", size=5.9, bold=True, align="center", color=C_BLUE)
            pdf.text(bx + 31, 22, "once (62.9 MiB)", size=5.4, align="center", color=C_BLUE)
            pdf.text(bx + 31, 17, "ptr-swap on rb", size=5.2, align="center", color=C_MUTED)
        elif i in (1, 2):
            pdf.arrow(bx + 31, 52, bx + 31, 39, color=C_TEAL, lw=0.8, head=3.2)
            pdf.rrect(bx - 1, 15, 64, 23, r=2, fill=(1, 1, 1), stroke=C_TEAL, lw=0.6)
            pdf.text(bx + 31, 29, f"Log (k,v,a,b)_{i}", size=5.9, bold=True, align="center", color=C_TEAL)
            pdf.text(bx + 31, 22, "0.47 MiB (134x", size=5.4, align="center", color=C_TEAL)
            pdf.text(bx + 31, 17, "smaller!)", size=5.4, align="center", color=C_TEAL)

    # Summary callout right side
    pdf.rrect(318, 15, 146, 54, r=3, fill=(1, 1, 1), stroke=C_TEAL, lw=0.7)
    pdf.text(391, 58, "On partial accept (j of k):", size=6.6, bold=True, align="center", color=C_TEAL)
    pdf.text(391, 48, "1. O(1) ptr-swap s->ssm <-> ck", size=6.1, align="center", color=C_INK)
    pdf.text(391, 39, "2. Parallel SIMD replay j steps", size=6.1, align="center", color=C_INK)
    pdf.text(391, 30, "   from logged (k, v, a, b) only", size=6.0, align="center", color=C_MUTED)
    pdf.text(391, 20, "Keeps 1-pass pred_carry active!", size=6.0, bold=True, align="center", color=C_TEAL)

    pdf.save(OUT / "fig2_ssm_rollback.pdf")


def make_fig3_qsa_and_mtp():
    """Two-panel chart: (a) QSA Attention & Batch Scaling, (b) MTP Draft Vocab vs. L3 Cache Cliff."""
    pdf = VectorPDF(480, 178)

    # Panel (a): QSA sparse attention latency + batch scaling
    x0, y0, pw, ph = 38, 28, 194, 126
    pdf.text(x0 + pw / 2, y0 + ph + 10, "(a) QSA Prefill Scaling (AVX-512 vs. AVX2)", size=7.8, bold=True, align="center", color=C_INK)
    pdf.rect(x0, y0, pw, ph, fill=(1, 1, 1), stroke=(0.75, 0.77, 0.80), lw=0.6)
    ymax = 600
    for yt in [0, 150, 300, 450, 600]:
        yy = y0 + ph * (yt / ymax)
        if yt > 0:
            pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5, dash="2 2")
        pdf.text(x0 - 4, yy - 2.5, str(yt), size=6.4, align="right", color=C_MUTED)
    pdf.text(x0 - 25, y0 + ph / 2, "tok/s", size=6.8, align="center", color=C_MUTED, rotate=90)

    bars_a = [
        ("v0.6\nb512",      246.0, C_SLATE, "246"),
        ("v0.9\nb512 12T",  492.2, C_BLUE,  "492"),
        ("v0.9\nb2048 12T", 497.4, C_BLUE,  "497"),
        ("v0.9\nb2048 16T", 564.0, C_TEAL,  "564"),
        ("AVX2\nb7 (no-c)",  89.9, C_GRAY,  "90"),
        ("AVX2\nb2048",     182.3, C_ORNG,  "182"),
    ]
    bw = 21.5
    step = pw / len(bars_a)
    for i, (lbl, val, col, vstr) in enumerate(bars_a):
        cx = x0 + (i + 0.5) * step
        bh = ph * (val / ymax)
        pdf.rect(cx - bw / 2, y0, bw, bh, fill=col)
        pdf.text(cx, y0 + bh + 2.5, vstr, size=6.1, bold=True, align="center", color=C_INK)
        lines = lbl.split("\n")
        pdf.text(cx, y0 - 9, lines[0], size=5.7, align="center", color=C_INK)
        if len(lines) > 1:
            pdf.text(cx, y0 - 16, lines[1], size=5.3, align="center", color=C_MUTED)

    # Panel (b): MTP Draft Vocab Size vs Draft Step Latency & L3 Cache
    x1, y1, pw1, ph1 = 276, 28, 194, 126
    pdf.text(x1 + pw1 / 2, y1 + ph1 + 10, "(b) MTP Draft Head Footprint & Latency (14T)", size=7.8, bold=True, align="center", color=C_INK)
    pdf.rect(x1, y1, pw1, ph1, fill=(1, 1, 1), stroke=(0.75, 0.77, 0.80), lw=0.6)
    ymax2 = 3.2
    for yt in [0.0, 0.8, 1.6, 2.4, 3.2]:
        yy = y1 + ph1 * (yt / ymax2)
        if yt > 0:
            pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5, dash="2 2")
        pdf.text(x1 - 4, yy - 2.5, f"{yt:.1f}", size=6.4, align="right", color=C_MUTED)
    pdf.text(x1 - 26, y1 + ph1 / 2, "ms / draft step", size=6.8, align="center", color=C_MUTED, rotate=90)

    bars_b = [
        ("Before\nscalar pick\n(32K, 56MB)",  2.60, C_RED,   "2.60 ms"),
        ("AVX-512\nspec_pick\n(32K, 56MB)",   1.72, C_SLATE, "1.72 ms"),
        ("L3-fit\n16K vocab\n(27.8MB, 14T)",  1.24, C_TEAL,  "1.24 ms"),
        ("AVX2\n16K vocab\n(27.8MB, 12T)",    1.71, C_ORNG,  "1.71 ms"),
    ]
    bw2 = 30.0
    step2 = pw1 / len(bars_b)
    for i, (lbl, val, col, vstr) in enumerate(bars_b):
        cx = x1 + (i + 0.5) * step2
        bh = ph1 * (val / ymax2)
        pdf.rect(cx - bw2 / 2, y1, bw2, bh, fill=col)
        pdf.text(cx, y1 + bh + 3, vstr, size=6.2, bold=True, align="center", color=C_INK)
        for li, ln in enumerate(lbl.split("\n")):
            pdf.text(cx, y1 - 8 - li * 6.5, ln, size=5.3, align="center", color=C_INK if li == 0 else C_MUTED)

    # Callout inside panel b
    pdf.rrect(x1 + 92, y1 + 90, 96, 28, r=2.5, fill=C_LTEAL, stroke=C_TEAL, lw=0.6)
    pdf.text(x1 + 140, y1 + 109, "32 MiB Zen 4 L3 fit:", size=5.9, bold=True, align="center", color=C_TEAL)
    pdf.text(x1 + 140, y1 + 101, "16K Q6_K head = 27.8 MB", size=5.6, align="center", color=C_INK)
    pdf.text(x1 + 140, y1 + 93, "2.1x faster drafting!", size=5.6, bold=True, align="center", color=C_TEAL)

    pdf.save(OUT / "fig3_qsa_and_mtp.pdf")


def make_fig4_haswell_longctx():
    """Haswell AVX2 long-context Q8_0 scaling (512 to 32K tokens): flat prefill & decode + rising MTP."""
    pdf = VectorPDF(480, 168)

    # Left panel: Prefill (tok/s) vs context (log-spaced x: 0.5k, 4k, 8k, 16k, 32k)
    xs_lbl = ["0.5K", "4K", "8K", "16K", "32K"]
    pp_v06 = [53.9, 24.7, 15.2, None, None]
    pp_v09 = [69.9, 64.2, 63.8, 62.8, 57.9]

    x0, y0, pw, ph = 38, 28, 194, 114
    pdf.text(x0 + pw / 2, y0 + ph + 10, "(a) Haswell AVX2 Q8_0 Prefill vs. Context", size=7.8, bold=True, align="center", color=C_INK)
    pdf.rect(x0, y0, pw, ph, fill=(1, 1, 1), stroke=(0.75, 0.77, 0.80), lw=0.6)
    for yt in [0, 20, 40, 60, 80]:
        yy = y0 + ph * (yt / 80)
        if yt > 0:
            pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5, dash="2 2")
        pdf.text(x0 - 4, yy - 2.5, str(yt), size=6.4, align="right", color=C_MUTED)
    pdf.text(x0 - 24, y0 + ph / 2, "tok/s", size=6.8, align="center", color=C_MUTED, rotate=90)

    def x_at(i, xa, pwa):
        return xa + 18 + i * ((pwa - 36) / (len(xs_lbl) - 1))

    for i, xl in enumerate(xs_lbl):
        pdf.text(x_at(i, x0, pw), y0 - 10, xl, size=6.4, align="center", color=C_INK)

    pts_old = [(x_at(i, x0, pw), y0 + ph * (v / 80)) for i, v in enumerate(pp_v06) if v is not None]
    pts_new = [(x_at(i, x0, pw), y0 + ph * (v / 80)) for i, v in enumerate(pp_v09)]
    pdf.polyline(pts_old, color=C_RED, lw=1.3, dash="3 2")
    pdf.polyline(pts_new, color=C_BLUE, lw=1.6)
    for (px, py), v in zip(pts_old, [v for v in pp_v06 if v is not None]):
        pdf.circle(px, py, 2.5, fill=C_RED)
        dx = -8 if v < 20 else 0
        pdf.text(px + dx, py - 9, f"{v:.1f}", size=5.7, align="center", color=C_RED)
    for (px, py), v in zip(pts_new, pp_v09):
        pdf.circle(px, py, 2.8, fill=C_BLUE)
        pdf.text(px, py + 4.5, f"{v:.1f}", size=5.8, bold=True, align="center", color=C_BLUE)

    # Legend inside panel a (clean white backdrop, zero overlap)
    pdf.rrect(x0 + 106, y0 + 8, 84, 24, r=2, fill=(1, 1, 1), stroke=C_GRID, lw=0.5)
    pdf.line(x0 + 110, y0 + 25, x0 + 122, y0 + 25, color=C_BLUE, lw=1.6)
    pdf.text(x0 + 125, y0 + 23, "Gwenedeg (QSA)", size=5.6, color=C_INK)
    pdf.line(x0 + 110, y0 + 15, x0 + 122, y0 + 15, color=C_RED, lw=1.3, dash="3 2")
    pdf.text(x0 + 125, y0 + 13, "Pre-QSA (4.2x slow)", size=5.5, color=C_RED)

    # Right panel: Decode (plain vs MTP) on Haswell AVX2 Q8_0
    tg_old = [8.3, 5.4, 4.3, None, None]
    tg_pln = [9.1, 8.9, 9.3, 9.1, None]
    tg_mtp = [10.0, None, 13.4, None, 14.4]

    x1, y1, pw1, ph1 = 276, 28, 194, 114
    pdf.text(x1 + pw1 / 2, y1 + ph1 + 10, "(b) Haswell AVX2 Q8_0 Decode vs. Context", size=7.8, bold=True, align="center", color=C_INK)
    pdf.rect(x1, y1, pw1, ph1, fill=(1, 1, 1), stroke=(0.75, 0.77, 0.80), lw=0.6)
    for yt in [0, 4, 8, 12, 16]:
        yy = y1 + ph1 * (yt / 16)
        if yt > 0:
            pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5, dash="2 2")
        pdf.text(x1 - 4, yy - 2.5, str(yt), size=6.4, align="right", color=C_MUTED)
    pdf.text(x1 - 22, y1 + ph1 / 2, "tok/s", size=6.8, align="center", color=C_MUTED, rotate=90)
    for i, xl in enumerate(xs_lbl):
        pdf.text(x_at(i, x1, pw1), y1 - 10, xl, size=6.4, align="center", color=C_INK)

    p_to = [(x_at(i, x1, pw1), y1 + ph1 * (v / 16)) for i, v in enumerate(tg_old) if v is not None]
    p_tp = [(x_at(i, x1, pw1), y1 + ph1 * (v / 16)) for i, v in enumerate(tg_pln) if v is not None]
    p_tm = [(x_at(i, x1, pw1), y1 + ph1 * (v / 16)) for i, v in enumerate(tg_mtp) if v is not None]
    pdf.polyline(p_to, color=C_RED, lw=1.3, dash="3 2")
    pdf.polyline(p_tp, color=C_BLUE, lw=1.6)
    pdf.polyline(p_tm, color=C_TEAL, lw=1.6)
    for (px, py), v in zip(p_to, [v for v in tg_old if v is not None]):
        pdf.circle(px, py, 2.4, fill=C_RED)
        pdf.text(px, py - 8.5, f"{v:.1f}", size=5.6, align="center", color=C_RED)
    for idx, ((px, py), v) in enumerate(zip(p_tp, [v for v in tg_pln if v is not None])):
        pdf.circle(px, py, 2.6, fill=C_BLUE)
        if idx == 0:
            pdf.text(px + 10, py - 3, f"{v:.1f}", size=5.7, bold=True, align="left", color=C_BLUE)
        else:
            pdf.text(px, py + 4, f"{v:.1f}", size=5.7, bold=True, align="center", color=C_BLUE)
    for (px, py), v in zip(p_tm, [v for v in tg_mtp if v is not None]):
        pdf.circle(px, py, 2.8, fill=C_TEAL)
        pdf.text(px, py + 4.5, f"{v:.1f}", size=5.8, bold=True, align="center", color=C_TEAL)

    pdf.rrect(x1 + 106, y1 + 6, 84, 30, r=2, fill=(1, 1, 1), stroke=C_GRID, lw=0.5)
    pdf.line(x1 + 110, y1 + 30, x1 + 122, y1 + 30, color=C_TEAL, lw=1.6)
    pdf.text(x1 + 125, y1 + 28, "MTP (to 89% acc)", size=5.5, color=C_TEAL)
    pdf.line(x1 + 110, y1 + 21, x1 + 122, y1 + 21, color=C_BLUE, lw=1.6)
    pdf.text(x1 + 125, y1 + 19, "Plain decode", size=5.5, color=C_BLUE)
    pdf.line(x1 + 110, y1 + 12, x1 + 122, y1 + 12, color=C_RED, lw=1.3, dash="3 2")
    pdf.text(x1 + 125, y1 + 10, "Pre-QSA baseline", size=5.5, color=C_RED)

    pdf.text(240, 4, "Host: Intel Xeon E5-1650 v3 (Haswell AVX2, 6C/12T, 251 GiB RAM), Qwen4-35B-A3B Q8_0 (--repack -k q8-dot).",
             size=6.0, align="center", color=C_MUTED)
    pdf.save(OUT / "fig4_haswell_longctx.pdf")


if __name__ == "__main__":
    make_fig1_zen4_head2head()
    make_fig2_ssm_rollback()
    make_fig3_qsa_and_mtp()
    make_fig4_haswell_longctx()
    print("Generated 4 vector PDF figures in", OUT)
