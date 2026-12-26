#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the zero-copy SSM rollback paper.
Zero external dependencies (pure Python minimal PDF 1.4 writer).
All numerical values come directly from measured Zen 4 (16-vCPU EPYC Genoa) ablations."""

import os
import math

os.makedirs("figs", exist_ok=True)


def _esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class VectorPDF:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.ops = []

    def set_fill(self, r, g, b):
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_stroke(self, r, g, b):
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def set_lw(self, lw):
        self.ops.append(f"{lw:.2f} w")

    def set_dash(self, arr=None):
        if not arr:
            self.ops.append("[] 0 d")
        else:
            s = " ".join(f"{x:.1f}" for x in arr)
            self.ops.append(f"[{s}] 0 d")

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.6):
        self.ops.append("q")
        if fill:
            self.set_fill(*fill)
        if stroke:
            self.set_stroke(*stroke)
            self.set_lw(lw)
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        if fill and stroke:
            self.ops.append("B")
        elif fill:
            self.ops.append("f")
        else:
            self.ops.append("S")
        self.ops.append("Q")

    def line(self, x1, y1, x2, y2, stroke=(0, 0, 0), lw=0.7, dash=None):
        self.ops.append("q")
        self.set_stroke(*stroke)
        self.set_lw(lw)
        if dash:
            self.set_dash(dash)
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.ops.append("Q")

    def arrow(self, x1, y1, x2, y2, color=(0.2, 0.2, 0.2), lw=0.9, dash=None):
        self.line(x1, y1, x2, y2, stroke=color, lw=lw, dash=dash)
        ang = math.atan2(y2 - y1, x2 - x1)
        ah = 4.2
        a1 = ang + 2.65
        a2 = ang - 2.65
        p1x, p1y = x2 + ah * math.cos(a1), y2 + ah * math.sin(a1)
        p2x, p2y = x2 + ah * math.cos(a2), y2 + ah * math.sin(a2)
        self.ops.append("q")
        self.set_fill(*color)
        self.ops.append(f"{x2:.2f} {y2:.2f} m {p1x:.2f} {p1y:.2f} l {p2x:.2f} {p2y:.2f} l f")
        self.ops.append("Q")

    def polyline(self, pts, stroke=(0, 0, 0), lw=1.2, dash=None):
        if len(pts) < 2:
            return
        self.ops.append("q")
        self.set_stroke(*stroke)
        self.set_lw(lw)
        if dash:
            self.set_dash(dash)
        cmds = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmds.append(f"{x:.2f} {y:.2f} l")
        cmds.append("S")
        self.ops.append(" ".join(cmds))
        self.ops.append("Q")

    def circle(self, cx, cy, r, fill=None, stroke=None, lw=0.8):
        k = 0.55228475 * r
        self.ops.append("q")
        if fill:
            self.set_fill(*fill)
        if stroke:
            self.set_stroke(*stroke)
            self.set_lw(lw)
        self.ops.append(
            f"{cx+r:.2f} {cy:.2f} m "
            f"{cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} c "
            f"{cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} c "
            f"{cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} c "
            f"{cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} c"
        )
        if fill and stroke:
            self.ops.append("B")
        elif fill:
            self.ops.append("f")
        else:
            self.ops.append("S")
        self.ops.append("Q")

    def text(self, x, y, s, size=8.0, bold=False, align="left", color=(0.12, 0.14, 0.18), rotate=0):
        font = "F2" if bold else "F1"
        est_w = len(s) * size * (0.54 if bold else 0.50)
        if rotate == 90:
            if align == "center":
                y -= est_w / 2.0
            elif align == "right":
                y -= est_w
        else:
            if align == "center":
                x -= est_w / 2.0
            elif align == "right":
                x -= est_w
        self.ops.append("q")
        self.set_fill(*color)
        self.ops.append("BT")
        self.ops.append(f"/{font} {size:.2f} Tf")
        if rotate != 0:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.ops.append(f"{c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} {x:.2f} {y:.2f} Tm")
        else:
            self.ops.append(f"1 0 0 1 {x:.2f} {y:.2f} Tm")
        self.ops.append(f"({_esc(s)}) Tj")
        self.ops.append("ET")
        self.ops.append("Q")

    def save(self, path):
        stream = ("\n".join(self.ops) + "\n").encode("latin-1")
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".encode("latin-1"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"endstream",
        ]
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objs, 1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("latin-1"))
            out.extend(obj)
            out.extend(b"\nendobj\n")
        xref = len(out)
        out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(
            f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1")
        )
        with open(path, "wb") as f:
            f.write(out)


# Palette (matches Papers 1 & 2)
C_INK   = (0.12, 0.14, 0.18)
C_MUTED = (0.42, 0.45, 0.50)
C_GRID  = (0.88, 0.90, 0.92)
C_BG    = (0.975, 0.980, 0.988)
C_BLUE  = (0.10, 0.36, 0.72)
C_TEAL  = (0.05, 0.55, 0.52)
C_AMBER = (0.85, 0.48, 0.06)
C_RED   = (0.78, 0.22, 0.20)
C_GRAY  = (0.56, 0.60, 0.66)
C_SLATE = (0.30, 0.35, 0.42)
C_LBLUE = (0.91, 0.95, 0.99)
C_LRED  = (0.99, 0.92, 0.92)
C_LTEAL = (0.90, 0.97, 0.96)
C_LAMB  = (0.99, 0.95, 0.89)


def make_fig1():
    """Protocol architecture: Naive multi-snapshot + memcpy vs q4e_rb zero-copy swap + parallel SIMD replay."""
    W, H = 520, 212
    pdf = VectorPDF(W, H)

    # Top panel: Naive Checkpointing + memcpy
    pdf.rect(6, 114, 508, 92, fill=C_BG, stroke=C_GRID, lw=0.7)
    pdf.text(14, 194, "(a) Naive Verify-Pass SSM Checkpointing + memcpy Rollback (k = 3 drafts, 63.11 MiB state)",
             size=8.2, bold=True, color=C_RED)

    # Token row boxes
    toks = [("b=0 (t)", "S(P+1)"), ("b=1 (d1)", "S(P+2)"), ("b=2 (d2)", "S(P+3)"), ("b=3 (d3)", "S(P+4)")]
    for idx, (tl, sl) in enumerate(toks):
        bx = 16 + idx * 78
        pdf.rect(bx, 162, 68, 22, fill=(1, 1, 1), stroke=C_SLATE, lw=0.7)
        pdf.text(bx + 34, 174.5, tl, size=6.6, bold=True, align="center", color=C_INK)
        pdf.text(bx + 34, 165.5, sl, size=6.1, align="center", color=C_MUTED)
        if idx < 3:
            pdf.arrow(bx + 68, 173, bx + 78, 173, color=C_SLATE, lw=0.8)
            pdf.arrow(bx + 34, 162, bx + 34, 146, color=C_RED, lw=0.9)
            pdf.rect(bx + 1, 122, 66, 23, fill=C_LRED, stroke=C_RED, lw=0.7)
            pdf.text(bx + 34, 134.5, f"ck[{idx}] = {sl}", size=6.0, bold=True, align="center", color=C_RED)
            pdf.text(bx + 34, 125.5, "63.11 MiB write", size=5.7, align="center", color=C_INK)

    # Right summary box for Naive
    pdf.rect(334, 122, 172, 62, fill=(1, 1, 1), stroke=C_RED, lw=0.8)
    pdf.text(420, 172, "Reject at j < k (e.g., j=1):", size=6.8, bold=True, align="center", color=C_RED)
    pdf.text(420, 160, "Verify writes: 3 x 63.11 = 189.3 MiB", size=6.3, align="center", color=C_INK)
    pdf.text(420, 149, "Rollback: memcpy(s->ssm, ck[j])", size=6.3, align="center", color=C_INK)
    pdf.text(420, 138, "+63.11 MiB R/W (3.04 ms @ 43.6 GB/s)", size=6.1, align="center", color=C_MUTED)
    pdf.text(420, 127, "Total (k=3): 5.55 ms | (k=7): 9.04 ms", size=6.5, bold=True, align="center", color=C_RED)

    # Bottom panel: q4e_rb Zero-Copy Rollback + Parallel SIMD Replay
    pdf.rect(6, 6, 508, 100, fill=C_BG, stroke=C_GRID, lw=0.7)
    pdf.text(14, 94, "(b) Gwenedeg q4e_rb: Single S(P+1) Snapshot + 16.5x Smaller Row Records + O(1) Swap + Parallel SIMD Replay",
             size=8.2, bold=True, color=C_BLUE)

    for idx, (tl, sl) in enumerate(toks):
        bx = 16 + idx * 78
        pdf.rect(bx, 62, 68, 22, fill=(1, 1, 1), stroke=C_SLATE, lw=0.7)
        pdf.text(bx + 34, 74.5, tl, size=6.6, bold=True, align="center", color=C_INK)
        pdf.text(bx + 34, 65.5, sl, size=6.1, align="center", color=C_MUTED)
        if idx < 3:
            pdf.arrow(bx + 68, 73, bx + 78, 73, color=C_SLATE, lw=0.8)
        if idx == 0:
            pdf.arrow(bx + 34, 62, bx + 34, 46, color=C_BLUE, lw=0.9)
            pdf.rect(bx + 1, 14, 66, 31, fill=C_LBLUE, stroke=C_BLUE, lw=0.8)
            pdf.text(bx + 34, 34.5, "ck[b0] = S(P+1)", size=5.9, bold=True, align="center", color=C_BLUE)
            pdf.text(bx + 34, 25.5, "saved ONCE", size=5.8, align="center", color=C_INK)
            pdf.text(bx + 34, 17.5, "(63.11 MiB)", size=5.6, align="center", color=C_MUTED)
        elif idx in (1, 2):
            pdf.arrow(bx + 34, 62, bx + 34, 46, color=C_TEAL, lw=0.9)
            pdf.rect(bx + 1, 14, 66, 31, fill=C_LTEAL, stroke=C_TEAL, lw=0.8)
            pdf.text(bx + 34, 35.0, f"rb[{idx-1}]: (k,v,a,b)", size=5.8, bold=True, align="center", color=C_TEAL)
            pdf.text(bx + 34, 26.0, "0.71 MiB dn (84.5x)", size=5.4, align="center", color=C_INK)
            pdf.text(bx + 34, 17.5, "+3.11 MiB conv", size=5.4, align="center", color=C_MUTED)

    # Right summary box for q4e_rb
    pdf.rect(334, 14, 172, 70, fill=(1, 1, 1), stroke=C_TEAL, lw=0.9)
    pdf.text(420, 72.5, "Truncate to P+1+j (0 <= j < k):", size=6.8, bold=True, align="center", color=C_TEAL)
    pdf.text(420, 61.0, "1. O(1) swap(s->ssm, ck[b0].st): 0 B copy!", size=6.2, bold=True, align="center", color=C_BLUE)
    pdf.text(420, 50.0, "2. If j > 0: restore 3.11 MiB conv (0.10 ms)", size=6.1, align="center", color=C_INK)
    pdf.text(420, 39.5, "3. Parallel 960-head SIMD replay (0.82 ms)", size=6.1, align="center", color=C_INK)
    pdf.text(420, 29.0, "   Identical FMA + vdec order -> 0-ULP exact", size=5.9, align="center", color=C_MUTED)
    pdf.text(420, 18.0, "Total (k=3): 1.10-2.09 ms (2.7-5.0x faster)", size=6.3, bold=True, align="center", color=C_TEAL)

    pdf.save("figs/fig1_rollback_protocol.pdf")


def make_fig2():
    """Two-panel rollback ablation plot (Zen 4 16T AVX-512): (a) k-sweep total overhead, (b) j-sweep replay breakdown."""
    W, H = 524, 168
    pdf = VectorPDF(W, H)

    # ---- Panel (a): Total verify+rollback latency vs draft length k ----
    ox, oy, pw, ph = 38, 30, 206, 112
    pdf.rect(ox, oy, pw, ph, fill=C_BG, stroke=C_GRID, lw=0.6)
    pdf.text(ox + pw / 2, oy + ph + 13, "(a) Verify Save + Rollback Overhead vs. Draft Length k",
             size=7.6, bold=True, align="center", color=C_INK)
    pdf.text(ox + pw / 2, oy + ph + 3.5, "(Zen 4 16T AVX-512, 30L x 32H, 63.11 MiB state)",
             size=6.2, align="center", color=C_MUTED)

    ymax = 10.0
    for yv in [0, 2, 4, 6, 8, 10]:
        yy = oy + ph * (yv / ymax)
        pdf.line(ox, yy, ox + pw, yy, stroke=C_GRID, lw=0.5)
        pdf.text(ox - 5, yy - 2.5, f"{yv}", size=6.3, align="right", color=C_MUTED)
    pdf.text(13, oy + ph / 2, "Total latency (ms)", size=6.6, bold=True, align="center", color=C_INK, rotate=90)

    ks = [1, 2, 3, 5, 7]
    # Measured Zen 4 16T AVX-512 medians (ms)
    naive_mc   = [4.206, 4.985, 5.546, 7.482, 9.042]
    naive_swap = [1.169, 1.947, 2.508, 4.445, 6.004]
    q4e_j0     = [1.130, 1.110, 1.100, 1.224, 1.499]
    q4e_jmax   = [1.130, 2.096, 2.013, 2.335, 2.654]  # k=1: j=0; k=2: save+j1; k=3: j2; k=5: j4; k=7: j6

    def kx(k):
        return ox + 14 + (k - 1) / 6.0 * (pw - 28)

    def ky(v):
        return oy + ph * (v / ymax)

    for k in ks:
        xx = kx(k)
        pdf.line(xx, oy, xx, oy - 3, stroke=C_MUTED, lw=0.6)
        pdf.text(xx, oy - 11, f"k={k}", size=6.5, align="center", color=C_INK)
    pdf.text(ox + pw / 2, oy - 23, "Speculative draft count k (k+1 verify rows)", size=6.6, bold=True, align="center", color=C_INK)

    series = [
        (naive_mc,   C_RED,   None,   "Naive ck + memcpy"),
        (naive_swap, C_AMBER, [3, 2], "Naive ck + O(1) swap"),
        (q4e_jmax,   C_TEAL,  None,   "q4e_rb (worst j=k-1)"),
        (q4e_j0,     C_BLUE,  None,   "q4e_rb (j=0 swap)"),
    ]
    for vals, col, dash, _ in series:
        pts = [(kx(k), ky(v)) for k, v in zip(ks, vals)]
        pdf.polyline(pts, stroke=col, lw=1.35, dash=dash)
        for px, py in pts:
            pdf.circle(px, py, 2.2, fill=col, stroke=(1, 1, 1), lw=0.5)

    # Callout annotations at k=3 and k=7
    pdf.text(kx(7) - 3, ky(9.042) + 4.5, "9.04", size=6.0, bold=True, align="right", color=C_RED)
    pdf.text(kx(7) - 3, ky(6.004) + 4.0, "6.00", size=6.0, bold=True, align="right", color=C_AMBER)
    pdf.text(kx(7) - 3, ky(2.654) + 4.5, "2.65 (3.4x)", size=5.9, bold=True, align="right", color=C_TEAL)
    pdf.text(kx(7) - 3, ky(1.499) - 8.5, "1.50 (6.0x)", size=5.9, bold=True, align="right", color=C_BLUE)

    # Legend inside panel (a) top-left
    lx, ly = ox + 6, oy + ph - 10
    for idx, (_, col, dash, lbl) in enumerate(series):
        yy = ly - idx * 9.5
        pdf.line(lx, yy + 2, lx + 12, yy + 2, stroke=col, lw=1.35, dash=dash)
        pdf.circle(lx + 6, yy + 2, 1.8, fill=col)
        pdf.text(lx + 15, yy, lbl, size=5.8, color=C_INK)

    # ---- Panel (b): Replay breakdown across accepted steps j (stacked bars vs memcpy floor) ----
    ox2, oy2, pw2, ph2 = 302, 30, 214, 112
    pdf.rect(ox2, oy2, pw2, ph2, fill=C_BG, stroke=C_GRID, lw=0.6)
    pdf.text(ox2 + pw2 / 2, oy2 + ph2 + 13, "(b) Rollback Latency vs. Accepted Drafts j (16T)",
             size=7.6, bold=True, align="center", color=C_INK)
    pdf.text(ox2 + pw2 / 2, oy2 + ph2 + 3.5, "(q4e_rb O(1) swap + conv restore + SIMD replay vs. memcpy)",
             size=6.1, align="center", color=C_MUTED)

    ymax2 = 3.5
    for yv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        yy = oy2 + ph2 * (yv / ymax2)
        pdf.line(ox2, yy, ox2 + pw2, yy, stroke=C_GRID, lw=0.45)
        if int(round(yv * 10)) % 10 == 0 or yv == 3.5:
            pdf.text(ox2 - 4, yy - 2.5, f"{yv:.1f}", size=6.2, align="right", color=C_MUTED)
    pdf.text(275, oy2 + ph2 / 2, "Rollback only (ms)", size=6.6, bold=True, align="center", color=C_INK, rotate=90)

    # Horizontal dashed reference line for memcpy(63.11 MiB) = 3.038 ms
    y_mc = oy2 + ph2 * (3.038 / ymax2)
    pdf.line(ox2, y_mc, ox2 + pw2, y_mc, stroke=C_RED, lw=1.1, dash=[4, 2])
    pdf.text(ox2 + pw2 - 4, y_mc + 3.5, "Naive memcpy(63.11 MiB): 3.04 ms", size=5.9, bold=True, align="right", color=C_RED)

    # Measured AVX-512 16T conv_cpy + replay_ms for j=0..6
    js = [0, 1, 2, 3, 4, 5, 6]
    conv_ms   = [0.000, 0.139, 0.097, 0.093, 0.121, 0.137, 0.124]
    replay512 = [0.000, 0.847, 0.817, 0.952, 0.990, 0.996, 1.031]
    replay2   = [0.000, 0.885, 0.955, 1.202, 1.140, 1.273, 1.342]  # conv + replay AVX2

    step_w = pw2 / len(js)
    bw = 10.0
    for idx, j in enumerate(js):
        cx = ox2 + (idx + 0.5) * step_w
        if j == 0:
            pdf.text(cx, oy2 + 5, "0.00", size=5.6, bold=True, align="center", color=C_BLUE)
            pdf.text(cx, oy2 + 13, "swap", size=5.3, align="center", color=C_BLUE)
        else:
            # Left bar: AVX-512 stacked (conv + replay)
            h_c = ph2 * (conv_ms[idx] / ymax2)
            h_r = ph2 * (replay512[idx] / ymax2)
            pdf.rect(cx - bw - 1, oy2, bw, h_c, fill=C_AMBER, stroke=C_INK, lw=0.35)
            pdf.rect(cx - bw - 1, oy2 + h_c, bw, h_r, fill=C_BLUE, stroke=C_INK, lw=0.35)
            tot512 = conv_ms[idx] + replay512[idx]
            pdf.text(cx - bw/2 - 1, oy2 + h_c + h_r + 2.5, f"{tot512:.2f}", size=5.2, bold=True, align="center", color=C_BLUE)
            # Right bar: AVX2 total
            h_a2 = ph2 * (replay2[idx] / ymax2)
            pdf.rect(cx + 1, oy2, bw, h_a2, fill=C_TEAL, stroke=C_INK, lw=0.35)
            pdf.text(cx + bw/2 + 1, oy2 + h_a2 + 2.5, f"{replay2[idx]:.2f}", size=5.2, align="center", color=C_TEAL)
        pdf.text(cx, oy2 - 11, f"j={j}", size=6.4, align="center", color=C_INK)
    pdf.text(ox2 + pw2 / 2, oy2 - 23, "Accepted draft tokens j before rejection", size=6.6, bold=True, align="center", color=C_INK)

    # Legend panel (b)
    ly2 = oy2 + ph2 - 22
    pdf.rect(ox2 + 6, ly2, 7, 5, fill=C_AMBER, stroke=C_INK, lw=0.3)
    pdf.text(ox2 + 15, ly2 + 0.3, "Conv restore (3.11 MiB)", size=5.6, color=C_INK)
    pdf.rect(ox2 + 6, ly2 - 9, 7, 5, fill=C_BLUE, stroke=C_INK, lw=0.3)
    pdf.text(ox2 + 15, ly2 - 8.7, "AVX-512 SIMD replay", size=5.6, color=C_INK)
    pdf.rect(ox2 + 114, ly2 - 9, 7, 5, fill=C_TEAL, stroke=C_INK, lw=0.3)
    pdf.text(ox2 + 123, ly2 - 8.7, "AVX2 conv+replay", size=5.6, color=C_INK)

    pdf.save("figs/fig2_rollback_ablations.pdf")


def make_fig3():
    """Two-panel plot: (a) DeltaNet recurrence kernel speedups (nb=1..512), (b) L3-resident MTP & rq_spec_pick."""
    W, H = 524, 168
    pdf = VectorPDF(W, H)

    # ---- Panel (a): DeltaNet recurrence speedup vs Baseline 2-pass across nb ----
    ox, oy, pw, ph = 38, 30, 208, 112
    pdf.rect(ox, oy, pw, ph, fill=C_BG, stroke=C_GRID, lw=0.6)
    pdf.text(ox + pw / 2, oy + ph + 13, "(a) 960-Head DeltaNet Kernel Speedup vs. 2-Pass Baseline",
             size=7.5, bold=True, align="center", color=C_INK)
    pdf.text(ox + pw / 2, oy + ph + 3.5, "(Zen 4 16T, 60.0 MiB state; all kernels 0-ULP bit-exact)",
             size=6.1, align="center", color=C_MUTED)

    ymax = 2.4
    for yv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        yy = oy + ph * (yv / ymax)
        pdf.line(ox, yy, ox + pw, yy, stroke=C_GRID, lw=0.5)
        pdf.text(ox - 4, yy - 2.5, f"{yv:.1f}x", size=6.2, align="right", color=C_MUTED)
    y1 = oy + ph * (1.0 / ymax)
    pdf.line(ox, y1, ox + pw, y1, stroke=C_GRAY, lw=0.8, dash=[3, 2])
    pdf.text(13, oy + ph / 2, "Speedup vs. 2-pass", size=6.6, bold=True, align="center", color=C_INK, rotate=90)

    nbs = ["1", "4", "8", "64", "512"]
    # Measured speedups vs Base2P (16T)
    pc_512  = [1.07, 1.18, 1.07, 1.26, 1.22]
    str_512 = [1.03, 1.12, 1.30, 1.85, 2.03]
    str_a2  = [1.02, 1.11, 1.20, 1.69, 1.74]

    step = pw / len(nbs)
    bw = 10.0
    for idx, lbl in enumerate(nbs):
        cx = ox + (idx + 0.5) * step
        vals = [(pc_512[idx], C_AMBER), (str_512[idx], C_BLUE), (str_a2[idx], C_TEAL)]
        for j, (v, col) in enumerate(vals):
            bx = cx + (j - 1.5) * (bw + 1.2)
            bh = ph * (v / ymax)
            pdf.rect(bx, oy, bw, bh, fill=col, stroke=C_INK, lw=0.35)
            if idx in (1, 3, 4):
                pdf.text(bx + bw / 2, oy + bh + 2.5, f"{v:.2f}", size=5.0, bold=(j == 1), align="center", color=col)
        pdf.text(cx, oy - 11, f"nb={lbl}", size=6.3, align="center", color=C_INK)
    pdf.text(ox + pw / 2, oy - 23, "Batch size nb (1=decode, 4=MTP3 verify, 512=prefill)", size=6.3, bold=True, align="center", color=C_INK)

    # Legend panel (a) top-left
    lx, ly = ox + 6, oy + ph - 10
    for idx, (col, lbl) in enumerate([
        (C_AMBER, "AVX-512 pred_carry (verify-safe)"),
        (C_BLUE,  "AVX-512 stripe32 (16 KiB L1d)"),
        (C_TEAL,  "AVX2 stripe16 (8 KiB L1d)"),
    ]):
        yy = ly - idx * 9.2
        pdf.rect(lx, yy, 7, 5, fill=col, stroke=C_INK, lw=0.3)
        pdf.text(lx + 10, yy + 0.3, lbl, size=5.6, color=C_INK)

    # ---- Panel (b): Masked-logit rq_spec_pick latency (us) & MTP draft cliff ----
    ox2, oy2, pw2, ph2 = 308, 30, 208, 112
    pdf.rect(ox2, oy2, pw2, ph2, fill=C_BG, stroke=C_GRID, lw=0.6)
    pdf.text(ox2 + pw2 / 2, oy2 + ph2 + 13, "(b) Masked-Logit rq_spec_pick Latency (V=248,320)",
             size=7.5, bold=True, align="center", color=C_INK)
    pdf.text(ox2 + pw2 / 2, oy2 + ph2 + 3.5, "(Scalar expf vs. SIMD threshold-skipping cut = m - 88)",
             size=6.1, align="center", color=C_MUTED)

    ymax2 = 2000.0
    for yv in [0, 500, 1000, 1500, 2000]:
        yy = oy2 + ph2 * (yv / ymax2)
        pdf.line(ox2, yy, ox2 + pw2, yy, stroke=C_GRID, lw=0.5)
        pdf.text(ox2 - 4, yy - 2.5, f"{yv}", size=6.2, align="right", color=C_MUTED)
    pdf.text(275, oy2 + ph2 / 2, "Latency per step (us)", size=6.6, bold=True, align="center", color=C_INK, rotate=90)

    # Measured us/step (exact=1 parity)
    vs = ["16K\n(27.8MB<L3)", "32K\n(55.6MB>L3)", "248K\n(Full 210MB)"]
    v_labels = ["16K (27.8 MB)", "32K (55.6 MB)", "248K (210 MB)"]
    scalar_us = [1696.9, 1547.3, 389.1]
    avx512_us = [74.7,   131.1,  220.8]
    avx2_us   = [89.2,   143.2,  228.2]
    sp512     = ["22.7x", "11.8x", "1.8x"]

    step2 = pw2 / 3.0
    bw2 = 14.0
    for idx in range(3):
        cx = ox2 + (idx + 0.5) * step2
        bars = [(scalar_us[idx], C_RED), (avx512_us[idx], C_BLUE), (avx2_us[idx], C_TEAL)]
        for j, (v, col) in enumerate(bars):
            bx = cx + (j - 1.5) * (bw2 + 1.5)
            bh = ph2 * (v / ymax2)
            pdf.rect(bx, oy2, bw2, bh, fill=col, stroke=C_INK, lw=0.35)
            if j == 0:
                pdf.text(bx + bw2 / 2, oy2 + bh + 2.5, f"{v:.0f}", size=5.5, bold=True, align="center", color=C_RED)
            elif j == 1:
                pdf.text(bx + bw2 / 2, oy2 + bh + 2.5, f"{v:.0f}", size=5.5, bold=True, align="center", color=C_BLUE)
            else:
                pdf.text(bx + bw2 / 2, oy2 + bh + 2.5, f"{v:.0f}", size=5.5, align="center", color=C_TEAL)
        # Speedup badge
        pdf.text(cx + 8, oy2 + ph2 * (max(avx512_us[idx], avx2_us[idx]) / ymax2) + 14,
                 sp512[idx], size=6.2, bold=True, align="center", color=C_BLUE)
        pdf.text(cx, oy2 - 11, v_labels[idx], size=6.0, align="center", color=C_INK)
    pdf.text(ox2 + pw2 / 2, oy2 - 23, "Active MTP draft vocabulary (--mtp-vocab / Q6_K size)",
             size=6.3, bold=True, align="center", color=C_INK)

    # Legend panel (b) top-right
    lx2, ly2 = ox2 + pw2 - 90, oy2 + ph2 - 10
    for idx, (col, lbl) in enumerate([
        (C_RED,  "Scalar expf (all 248K)"),
        (C_BLUE, "AVX-512 cut=m-88"),
        (C_TEAL, "AVX2 cut=m-88"),
    ]):
        yy = ly2 - idx * 9.2
        pdf.rect(lx2, yy, 7, 5, fill=col, stroke=C_INK, lw=0.3)
        pdf.text(lx2 + 10, yy + 0.3, lbl, size=5.6, color=C_INK)

    pdf.save("figs/fig3_deltanet_and_mtp.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated figs/fig1_rollback_protocol.pdf, fig2_rollback_ablations.pdf, fig3_deltanet_and_mtp.pdf")
