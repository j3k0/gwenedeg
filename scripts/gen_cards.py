#!/usr/bin/env python3
"""Generate crisp 1600x900 (2x supersampled) benchmark & overview cards under docs/img/."""
from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
F_SANS      = str(FONT_DIR / "DejaVuSans.ttf")
F_SANS_BOLD = str(FONT_DIR / "DejaVuSans-Bold.ttf")
F_MONO      = str(FONT_DIR / "DejaVuSansMono.ttf")
F_MONO_BOLD = str(FONT_DIR / "DejaVuSansMono-Bold.ttf")

# Palette matching Gwenedeg site & original cards
BG          = (11, 16, 29)
CARD_BG     = (17, 24, 41)
CARD_BORDER = (35, 48, 71)
GRID        = (28, 39, 59)
TEAL        = (18, 201, 158)
TEAL_BG     = (13, 46, 46)
TEAL_BDR    = (24, 118, 98)
AMBER       = (245, 158, 11)
RED_BG      = (61, 20, 28)
RED_BDR     = (140, 39, 56)
RED_TXT     = (255, 115, 128)
SLATE_BAR1  = (110, 123, 145)
SLATE_BAR2  = (73, 84, 103)
WHITE       = (244, 247, 252)
MUTED       = (152, 166, 189)
DIM         = (106, 120, 144)

S = 2  # 2x supersampling for crisp edges and typography
W, H = 1600, 900


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size * S)


def sx(v: float) -> int:
    return int(round(v * S))


class Card:
    def __init__(self):
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)
        # Top teal accent bar
        self.d.rectangle([0, 0, W * S, sx(6)], fill=TEAL)

    def rrect(self, x, y, w, h, r=14, fill=CARD_BG, outline=CARD_BORDER, width=1.5):
        self.d.rounded_rectangle(
            [sx(x), sx(y), sx(x + w), sx(y + h)],
            radius=sx(r),
            fill=fill,
            outline=outline,
            width=max(1, sx(width)) if outline else 0,
        )

    def bar(self, x, y, w, h, fill=TEAL, r=6):
        if w < 2:
            w = 2
        self.d.rounded_rectangle(
            [sx(x), sx(y), sx(x + w), sx(y + h)],
            radius=sx(min(r, h / 2, w / 2)),
            fill=fill,
        )

    def line(self, x1, y1, x2, y2, fill=GRID, width=1.2):
        self.d.line([sx(x1), sx(y1), sx(x2), sx(y2)], fill=fill, width=max(1, sx(width)))

    def text(self, x, y, s, fpath=F_SANS, size=18, fill=WHITE, anchor="lt"):
        f = font(fpath, size)
        self.d.text((sx(x), sx(y)), s, font=f, fill=fill, anchor=anchor)

    def text_w(self, s, fpath=F_SANS, size=18) -> float:
        f = font(fpath, size)
        box = self.d.textbbox((0, 0), s, font=f)
        return (box[2] - box[0]) / S

    def pill(self, x, y, s, fill=TEAL_BG, outline=TEAL_BDR, txt=TEAL, size=13, pad_x=14, h=28, align="left"):
        tw = self.text_w(s, F_MONO_BOLD, size)
        pw = tw + pad_x * 2
        if align == "right":
            x = x - pw
        elif align == "center":
            x = x - pw / 2
        self.rrect(x, y, pw, h, r=h / 2, fill=fill, outline=outline, width=1.3)
        self.text(x + pw / 2, y + h / 2, s, F_MONO_BOLD, size, txt, anchor="mm")
        return pw

    def header(self, badge: str, pill_txt: str, title: str, subtitle: str):
        self.text(64, 42, badge, F_MONO_BOLD, 17, TEAL)
        bw = self.text_w(badge, F_MONO_BOLD, 17)
        self.pill(64 + bw + 24, 37, pill_txt, size=12, pad_x=14, h=26)
        self.text(W - 64, 42, "fovea.cc/gwenedeg", F_MONO, 15, MUTED, anchor="rt")
        self.text(64, 88, title, F_SANS_BOLD, 42, WHITE)
        self.text(64, 144, subtitle, F_SANS, 18, MUTED)

    def footer(self, left_cmd: str, right_txt: str = "fovea.cc/gwenedeg • github.com/j3k0/gwenedeg"):
        self.line(64, 826, W - 64, 826, fill=CARD_BORDER, width=1.2)
        self.text(64, 848, left_cmd, F_MONO, 14, MUTED)
        self.text(W - 64, 848, right_txt, F_MONO, 14, DIM, anchor="rt")

    def save(self, name: str):
        out = self.im.resize((W, H), Image.Resampling.LANCZOS)
        out.save(OUT / name, format="PNG", optimize=True)
        print("Wrote", OUT / name)


def make_card5_overview():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "PURE C99 • ZERO DEPS • MIT",
        "Gwenedeg v0.12 — Fast, Bit-Exact CPU Inference",
        "Plain C99 (libc + libm + pthreads) for Qwen4, Mistral 5, Qwen3 / 3.5 / 3.8 & Inkling-2 • Single portable binary & Docker",
    )

    tiles = [
        ("53.4 tok/s", TEAL, "ZEN 4 • AVX-512", "Qwen4-35B Decode on Zen 4",
         "687 tok/s 8K prefill • 47.2 plain • 16 vCPU.",
         "UD-IQ4_XS --repack • 256K ctx • 30 GiB RAM."),
        ("20.1 tok/s", TEAL, "2019 ZEN 2 • AVX2", "Mistral 5 95B on 2019 Zen 2",
         "176.6 tok/s 4K prefill • 171.0 @ 16K (32C).",
         "NemoChonk-95B MXFP4 • AVX2 only, no AVX-512."),
        ("Exact MTP", TEAL, "0-ULP PARITY", "Zero-Copy SSM Rollback",
         "Built-in MTP head (Qwen4, Mistral 5, Qwen3.8)",
         "— 100% byte-identical to plain decode."),
        ("Q4T-v1", AMBER, "4.50 BPW TILED", "49% Lower KL, 0 ms Repack",
         "SIMD pre-tiled 4-bit MoE + disk-backed",
         "--repack-cache for instant model switches."),
        ("Up to 6.9×", TEAL, "OPENAI + CLAUDE", "Multi-Client & 32K Serving",
         "Continuous batching, 8/4-bit KV, --kv-disk,",
         "OpenAI + Anthropic API (direct Claude Code)."),
        ("1 Command", TEAL, "PORTABLE + DOCKER", "Self-Dispatching & Dashboard",
         "Auto-dispatches AVX-512 BF16 / VNNI / AVX2 / v2",
         "• Embedded offline web UI & chat playground."),
    ]

    tw, th = 472, 260
    gx, gy = 28, 28
    x0, y0 = 64, 212
    for idx, (big, col, tag, sub, l1, l2) in enumerate(tiles):
        col_i, row_i = idx % 3, idx // 3
        tx = x0 + col_i * (tw + gx)
        ty = y0 + row_i * (th + gy)
        c.rrect(tx, ty, tw, th, r=16)
        c.bar(tx + 30, ty + 32, 44, 5, fill=col, r=2.5)
        if col == AMBER:
            c.pill(tx + tw - 24, ty + 22, tag, fill=(48, 33, 12), outline=(140, 92, 18), txt=AMBER, size=11, pad_x=10, h=22, align="right")
        else:
            c.pill(tx + tw - 24, ty + 22, tag, size=11, pad_x=10, h=22, align="right")
        c.text(tx + 30, ty + 62, big, F_SANS_BOLD, 38, col)
        c.text(tx + 30, ty + 122, sub, F_SANS_BOLD, 20, WHITE)
        c.text(tx + 30, ty + 162, l1, F_SANS, 15, MUTED)
        c.text(tx + 30, ty + 188, l2, F_SANS, 15, MUTED)

    c.footer("$ docker run --rm -p 8080:8080 -v gwenedeg-models:/models jeko/gwenedeg serve qwen4-35b-a3b-q4t")
    c.save("card5_overview_bento.png")


def make_card1_qwen4_zen4():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "CPU INFERENCE • ZEN 4 AVX-512",
        "Qwen4-35B-A3B on 30 GiB RAM — Pure CPU",
        "Same-box head-to-head • AMD EPYC Genoa (AVX-512 VNNI/BF16) • UD-IQ4_XS (19.2 GiB + SSD Engram)",
    )

    kpis = [
        ("53.4 tok/s", TEAL, "Exact MTP Decode (256K ctx)", "47.2 plain @ 16T • 41.3 plain @ 12T (+50% vs ik)"),
        ("687 tok/s", TEAL, "8K QSA Prefill (16 vCPU)", "478 pp504 • 504 pp2400 @ 12T (+102% vs ik)"),
        ("Fits 30 GiB", AMBER, "Lossless VNNI tiled --repack", "ik_llama.cpp -rtr 1 OOM-killed on 30 GiB"),
    ]
    kw, kh = 472, 134
    for i, (val, col, s1, s2) in enumerate(kpis):
        kx = 64 + i * (kw + 28)
        c.rrect(kx, 192, kw, kh, r=14)
        c.text(kx + 28, 212, val, F_SANS_BOLD, 36, col)
        c.text(kx + 28, 266, s1, F_SANS, 16, WHITE)
        c.text(kx + 28, 294, s2, F_SANS, 14, MUTED)

    # Chart box
    c.rrect(64, 352, 1472, 444, r=16)
    c.text(98, 378, "Same-Host Throughput Comparison (higher is better)", F_SANS_BOLD, 21, WHITE)
    # Legend
    c.bar(1010, 382, 18, 18, fill=TEAL, r=4)
    c.text(1036, 381, "Gwenedeg v0.12 --repack", F_SANS, 15, MUTED)
    c.bar(1275, 382, 18, 18, fill=SLATE_BAR1, r=4)
    c.text(1301, 381, "ik_llama.cpp (-rtr 0)", F_SANS, 15, MUTED)

    bx, bw = 415, 860
    # Decode group FIRST
    c.text(98, 422, "TOKEN DECODE (128 tokens)", F_MONO_BOLD, 13, TEAL)
    max_tg = 60.0
    for tick in (0, 20, 40, 60):
        tx = bx + bw * (tick / max_tg)
        c.line(tx, 444, tx, 558, fill=GRID, width=1.0)
        c.text(tx, 562, str(tick), F_MONO, 12, DIM, anchor="mt")
    c.text(bx + bw + 30, 562, "tok/s", F_MONO, 12, DIM)

    tg_rows = [
        ("Gwenedeg v0.12 (128K MTP)", 53.4, TEAL, "53.4 tok/s", "+50% vs ik"),
        ("Gwenedeg v0.12 (16T plain)", 47.2, TEAL, "47.2 tok/s  (41.3 @ 12T)", "256K q8-dot KV"),
        ("ik_llama.cpp (-rtr 0, 12T plain)", 35.7, SLATE_BAR1, "35.7 tok/s", None),
    ]
    for i, (lbl, val, col, vtxt, tag) in enumerate(tg_rows):
        ry = 448 + i * 36
        c.text(bx - 22, ry + 13, lbl, F_SANS_BOLD if col == TEAL else F_SANS, 16, WHITE if col == TEAL else MUTED, anchor="rm")
        w_bar = bw * (val / max_tg)
        c.bar(bx, ry, w_bar, 26, fill=col, r=6)
        c.text(bx + w_bar + 14, ry + 13, vtxt, F_MONO_BOLD if col == TEAL else F_MONO, 15, WHITE if col == TEAL else MUTED, anchor="lm")
        if tag:
            c.pill(1498, ry, tag, size=11, pad_x=12, h=25, align="right")

    # Divider
    c.line(98, 592, 1502, 592, fill=GRID, width=1.2)

    # Prefill group SECOND
    c.text(98, 608, "PROMPT PREFILL", F_MONO_BOLD, 13, TEAL)
    max_pp = 700.0
    for tick in (0, 200, 400, 600):
        tx = bx + bw * (tick / max_pp)
        c.line(tx, 630, tx, 768, fill=GRID, width=1.0)
        c.text(tx, 772, str(tick), F_MONO, 12, DIM, anchor="mt")
    c.text(bx + bw + 30, 772, "tok/s", F_MONO, 12, DIM)

    pp_rows = [
        ("Gwenedeg v0.12 (16T, 8K QSA)", 687.3, TEAL, "687.3 tok/s", "2.9x vs ik"),
        ("Gwenedeg v0.12 (12T, pp504)", 478.0, TEAL, "478.0 tok/s", "+102% vs ik"),
        ("ik_llama.cpp (-rtr 0, 12T)", 236.3, SLATE_BAR1, "236.3 tok/s", None),
    ]
    for i, (lbl, val, col, vtxt, tag) in enumerate(pp_rows):
        ry = 634 + i * 34
        c.text(bx - 22, ry + 12, lbl, F_SANS_BOLD if col == TEAL else F_SANS, 15, WHITE if col == TEAL else MUTED, anchor="rm")
        w_bar = bw * (val / max_pp)
        c.bar(bx, ry, w_bar, 24, fill=col, r=5)
        c.text(bx + w_bar + 14, ry + 12, vtxt, F_MONO_BOLD if col == TEAL else F_MONO, 14, WHITE if col == TEAL else MUTED, anchor="lm")
        if tag:
            c.pill(1498, ry - 1, tag, size=11, pad_x=12, h=24, align="right")

    ry_oom = 634 + 3 * 34
    c.text(bx - 22, ry_oom + 12, "ik_llama.cpp (-rtr 1)", F_SANS, 15, MUTED, anchor="rm")
    c.pill(bx, ry_oom, "OOM-KILLED ON 30 GiB RAM", fill=RED_BG, outline=RED_BDR, txt=RED_TXT, size=11, pad_x=14, h=24)

    c.footer("$ docker run --rm -p 8080:8080 -v gwenedeg-models:/models jeko/gwenedeg serve qwen4-35b-a3b-q4t",
             "Pure C99 • Zero deps • Bit-exact")
    c.save("card1_qwen4_zen4.png")


def make_card2_q4t_haswell():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "NATIVE Q4T-v1 FORMAT • HASWELL AVX2",
        "Q4T-v1: Half the KL Divergence, 0 ms MoE Repack",
        "Qwen4-35B-A3B • Lloyd-Max 4-bit MoE + Q8_0 trunk • 0-ULP bit-exact across AVX-512, AVX2 & scalar",
    )

    # Left panel: KL quality
    c.rrect(64, 198, 720, 594, r=16)
    c.text(98, 228, "Quantization Quality vs Q8_0 Reference", F_SANS_BOLD, 22, WHITE)
    c.text(98, 260, "Beagle Ch.1 (590 tokens) • KL Divergence (lower is better)", F_SANS, 15, MUTED)

    c.rrect(98, 298, 652, 92, r=12, fill=TEAL_BG, outline=TEAL_BDR, width=1.4)
    c.text(122, 322, "49% lower KL", F_SANS_BOLD, 28, TEAL)
    c.text(358, 324, "than ISTA-DASLab IQ3_XXS", F_SANS_BOLD, 18, WHITE)
    c.text(358, 354, "82.7% top-1 agreement • 0.9634 cosine sim", F_MONO, 13, MUTED)

    kl_rows = [
        ("Q4T-v1 (20.2 GiB)", "PPL 9.19 • Top-1 82.7%", 0.219, TEAL, "KL 0.219"),
        ("IQ3_XXS (14.5 GiB)", "PPL 10.15 • Top-1 77.5%", 0.429, SLATE_BAR1, "KL 0.429"),
        ("Q8_0 ref (35.6 GiB)", "PPL 9.47 • Reference (100%)", 0.008, AMBER, "KL 0.000"),
    ]
    for i, (lbl, meta, val, col, vtxt) in enumerate(kl_rows):
        ry = 434 + i * 114
        c.text(98, ry, lbl, F_SANS_BOLD if col == TEAL else F_SANS, 18, WHITE if col == TEAL else MUTED)
        c.text(748, ry + 2, meta, F_MONO, 13, MUTED, anchor="rt")
        w_bar = max(12, 460 * (val / 0.45))
        c.bar(98, ry + 34, w_bar, 32, fill=col, r=7)
        c.text(98 + w_bar + 16, ry + 50, vtxt, F_MONO_BOLD if col == TEAL else F_MONO, 16, WHITE if col == TEAL else MUTED, anchor="lm")

    # Right panel: Haswell AVX2
    c.rrect(816, 198, 720, 594, r=16)
    c.text(850, 228, "Same-Box Haswell AVX2 (2014 CPU)", F_SANS_BOLD, 22, WHITE)
    c.text(850, 260, "Xeon E5-1650 v3 (6C/12T, AVX2) • tg128 MTP & pp504", F_SANS, 15, MUTED)

    c.rrect(850, 298, 652, 92, r=12, fill=TEAL_BG, outline=TEAL_BDR, width=1.4)
    c.text(874, 322, "13.0 tok/s", F_SANS_BOLD, 28, TEAL)
    c.text(1080, 324, "Beats ik_llama.cpp on AVX2", F_SANS_BOLD, 18, WHITE)
    c.text(1080, 354, "Q4T --all (0 ms repack) • Q8_0 66.7 tok/s pp", F_MONO, 13, MUTED)

    hx_rows = [
        ("Gwenedeg Q4T --all (0 ms repack)", "12.6 plain • 19.8 GiB", 13.0, TEAL),
        ("Gwenedeg IQ3_XXS (--repack)", "11.0 plain • 63.3 pp504", 11.6, TEAL),
        ("Gwenedeg Q4T-v1 (--repack)", "9.6 plain • 63.8 pp504", 11.2, TEAL),
        ("ik_llama.cpp IQ3_XXS (-rtr 1, 6T)", "59.7 pp504 • best threads", 11.1, SLATE_BAR1),
        ("Gwenedeg Q8_0 (--repack)", "66.7 pp504 • 14.4 @ 32K", 10.3, AMBER),
    ]
    for i, (lbl, meta, val, col) in enumerate(hx_rows):
        ry = 420 + i * 72
        c.text(850, ry, lbl, F_SANS_BOLD if col == TEAL else F_SANS, 16, WHITE if col == TEAL else MUTED)
        c.text(1502, ry + 2, meta, F_MONO, 12, MUTED, anchor="rt")
        w_bar = 470 * (val / 14.0)
        c.bar(850, ry + 26, w_bar, 24, fill=col, r=6)
        c.text(850 + w_bar + 14, ry + 38, f"{val:.1f} tok/s", F_MONO_BOLD if col == TEAL else F_MONO, 15, WHITE if col == TEAL else MUTED, anchor="lm")

    c.footer("Model: huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF")
    c.save("card2_q4t_quality_speed.png")


def make_card3_server_batching():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "MULTI-CLIENT SERVING • 32K CTX",
        "Built for Real CPU Serving: Up to 6.9× Faster at 32K",
        "Qwen3.8-27B IQ3_S (12.1 GB) • AMD EPYC Genoa (Zen 4), 14 threads • Continuous batching + MTP + q8-dot KV",
    )

    c.rrect(64, 198, 1472, 594, r=16)
    c.text(98, 228, "Decode Throughput by Workload (tok/s, higher is better)", F_SANS_BOLD, 21, WHITE)
    c.bar(930, 232, 18, 18, fill=TEAL, r=4)
    c.text(956, 231, "Gwenedeg", F_SANS, 15, MUTED)
    c.bar(1110, 232, 18, 18, fill=SLATE_BAR1, r=4)
    c.text(1136, 231, "ik_llama.cpp", F_SANS, 15, MUTED)
    c.bar(1290, 232, 18, 18, fill=SLATE_BAR2, r=4)
    c.text(1316, 231, "llama.cpp", F_SANS, 15, MUTED)

    bx, bw = 370, 740
    max_v = 27.0
    for tick in (0, 5, 10, 15, 20, 25):
        tx = bx + bw * (tick / max_v)
        c.line(tx, 276, tx, 742, fill=GRID, width=1.0)
        c.text(tx, 750, str(tick), F_MONO, 13, DIM, anchor="mt")
    c.text(bx + bw + 8, 750, "tok/s", F_MONO, 13, DIM)

    groups = [
        ("4-Client Aggregate", "(thinking off)", 26.2, 8.60, 5.30, "3.0x vs ik • 4.9x vs llama"),
        ("1-Client Decode", "(thinking off)", 21.2, 11.3, 4.90, "1.9x vs ik • 4.3x vs llama"),
        ("32K Session Follow-Up", "(cached prefix)", 14.8, 2.16, 3.88, "6.9x vs ik • 3.8x vs llama"),
        ("32K Session Cold Turn", "(long context)", 14.0, 2.54, 3.83, "5.5x vs ik • 3.7x vs llama"),
    ]
    for i, (t1, t2, vg, vi, vl, badge) in enumerate(groups):
        gy = 294 + i * 112
        c.text(bx - 24, gy + 24, t1, F_SANS_BOLD, 18, WHITE, anchor="rm")
        c.text(bx - 24, gy + 50, t2, F_SANS, 14, MUTED, anchor="rm")
        # Gwenedeg
        wg = bw * (vg / max_v)
        c.bar(bx, gy, wg, 26, fill=TEAL, r=6)
        c.text(bx + wg + 12, gy + 13, f"{vg:.1f} tok/s", F_MONO_BOLD, 15, WHITE, anchor="lm")
        # ik
        wi = bw * (vi / max_v)
        c.bar(bx, gy + 32, wi, 20, fill=SLATE_BAR1, r=5)
        c.text(bx + wi + 12, gy + 42, f"{vi:.2f}", F_MONO, 13, MUTED, anchor="lm")
        # llama
        wl = bw * (vl / max_v)
        c.bar(bx, gy + 56, wl, 20, fill=SLATE_BAR2, r=5)
        c.text(bx + wl + 12, gy + 66, f"{vl:.2f}", F_MONO, 13, DIM, anchor="lm")
        c.pill(1502, gy + 1, badge, size=12, pad_x=14, h=26, align="right")

    c.footer("OpenAI + Anthropic API (Claude Code) • Built-in Dashboard • Bit-exact across threads & batches")
    c.save("card3_server_batching.png")


def make_card4_small_models():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "SMALL Q8_0 • 8-CORE RYZEN",
        "2,670+ tok/s Prefill on an 8-Core CPU",
        "AMD Ryzen 7 7700 (Zen 4, AVX-512 VNNI) • 8 threads • Same-box prompt prefill (~512 tok, Q8_0) • Up to 4,676 tok/s on 14T EPYC",
    )

    c.rrect(64, 198, 1472, 594, r=16)
    c.text(98, 228, "Prompt Prefill Speed by Model (tok/s, higher is better)", F_SANS_BOLD, 21, WHITE)
    c.bar(930, 232, 18, 18, fill=TEAL, r=4)
    c.text(956, 231, "Gwenedeg", F_SANS, 15, MUTED)
    c.bar(1110, 232, 18, 18, fill=SLATE_BAR1, r=4)
    c.text(1136, 231, "ik_llama.cpp", F_SANS, 15, MUTED)
    c.bar(1290, 232, 18, 18, fill=SLATE_BAR2, r=4)
    c.text(1316, 231, "llama.cpp", F_SANS, 15, MUTED)

    bx, bw = 350, 740
    rows = [
        ("Qwen3-0.6B", "Q8_0 • 639 MB", 2672, 2386, 1082, 2800.0, "2.5x vs llama • +12% vs ik"),
        ("Qwen3.5-0.8B", "Q8_0 • 812 MB", 2373, 2165, 905, 2800.0, "2.6x vs llama • +10% vs ik"),
        ("Qwen3.5-4B", "Q8_0 • 4.5 GB (own scale)", 420, 410, 149, 480.0, "2.8x vs llama • +2% vs ik"),
    ]
    for i, (name, sub, vg, vi, vl, vmax, badge) in enumerate(rows):
        gy = 300 + i * 162
        if i == 2:
            c.line(98, gy - 26, 1502, gy - 26, fill=GRID, width=1.2)
        c.text(bx - 28, gy + 26, name, F_SANS_BOLD, 22, WHITE, anchor="rm")
        c.text(bx - 28, gy + 58, sub, F_MONO, 13, MUTED, anchor="rm")
        wg = bw * (vg / vmax)
        c.bar(bx, gy, wg, 30, fill=TEAL, r=6)
        c.text(bx + wg + 14, gy + 15, f"{vg:,} tok/s", F_MONO_BOLD, 16, WHITE, anchor="lm")
        wi = bw * (vi / vmax)
        c.bar(bx, gy + 38, wi, 24, fill=SLATE_BAR1, r=5)
        c.text(bx + wi + 14, gy + 50, f"{vi:,}", F_MONO, 14, MUTED, anchor="lm")
        wl = bw * (vl / vmax)
        c.bar(bx, gy + 70, wl, 24, fill=SLATE_BAR2, r=5)
        c.text(bx + wl + 14, gy + 82, f"{vl:,}", F_MONO, 14, DIM, anchor="lm")
        c.pill(1502, gy + 2, badge, size=12, pad_x=14, h=26, align="right")

    c.footer('$ docker run --rm -it -v gwenedeg-models:/models jeko/gwenedeg qwen3-0.6b -i "Hello!"')
    c.save("card4_small_models_zen4.png")


def make_card6_mistral5_zen2():
    c = Card()
    c.header(
        "GWENEDEG v0.12",
        "MISTRAL 5 • 2019 ZEN 2 AVX2",
        "Mistral 5 NemoChonk-95B on a 2019 Zen 2 CPU",
        "AMD EPYC 7502P (32C AVX2, no AVX-512) • MXFP4 (55.8 GiB) • Lossless BF16 Panel Repack + Shared BLIS X",
    )

    kpis = [
        ("20.1 tok/s", TEAL, "Exact MTP Decode (+23.3%)", "--mtp-vocab 32768 • 100% byte-exact plain == MTP"),
        ("176.6 tok/s", TEAL, "4K Prefill (+63.8% vs v0.10)", "Flat 171.0 tok/s @ 16K context (<3.2% drop)"),
        ("256K ctx", AMBER, "Sparse MQA + DSA Indexer", "O(n) radix top-K • chunk-cached FP32 MQA"),
    ]
    kw, kh = 472, 134
    for i, (val, col, s1, s2) in enumerate(kpis):
        kx = 64 + i * (kw + 28)
        c.rrect(kx, 192, kw, kh, r=14)
        c.text(kx + 28, 212, val, F_SANS_BOLD, 36, col)
        c.text(kx + 28, 266, s1, F_SANS, 16, WHITE)
        c.text(kx + 28, 294, s2, F_SANS, 14, MUTED)

    c.rrect(64, 352, 1472, 444, r=16)
    c.text(98, 378, "Zen 2 Optimization Gains (EPYC 7502P, 32 physical cores, -b 512 --repack, F16 KV)", F_SANS_BOLD, 20, WHITE)
    c.bar(1080, 382, 18, 18, fill=TEAL, r=4)
    c.text(1106, 381, "Gwenedeg v0.12", F_SANS, 15, MUTED)
    c.bar(1290, 382, 18, 18, fill=SLATE_BAR1, r=4)
    c.text(1316, 381, "v0.10/v0.11 baseline", F_SANS, 15, MUTED)

    bx, bw = 410, 740
    # Decode group FIRST
    c.text(98, 422, "TOKEN DECODE (TG128, 100% byte-identical plain == MTP)", F_MONO_BOLD, 13, TEAL)
    max_tg = 24.0
    for tick in (0, 6, 12, 18, 24):
        tx = bx + bw * (tick / max_tg)
        c.line(tx, 444, tx, 558, fill=GRID, width=1.0)
        c.text(tx, 562, str(tick), F_MONO, 12, DIM, anchor="mt")
    c.text(bx + bw + 34, 562, "tok/s", F_MONO, 12, DIM)

    tg_rows = [
        ("Gwenedeg v0.12 MTP (-G 3)", 20.1, TEAL, "19.7–20.1 tok/s", "+23.3% vs v0.10"),
        ("Gwenedeg v0.10 MTP (-G 3)", 16.3, SLATE_BAR1, "16.3 tok/s", None),
        ("Gwenedeg v0.12 Plain", 9.0, AMBER, "9.0 tok/s  (8.7 in v0.10)", "102.6 GB/s DDR4"),
    ]
    for i, (lbl, val, col, vtxt, badge) in enumerate(tg_rows):
        ry = 448 + i * 36
        c.text(bx - 24, ry + 13, lbl, F_SANS_BOLD if col == TEAL else F_SANS, 16, WHITE if col == TEAL else MUTED, anchor="rm")
        w_bar = bw * (val / max_tg)
        c.bar(bx, ry, w_bar, 26, fill=col, r=6)
        c.text(bx + w_bar + 12, ry + 13, vtxt, F_MONO_BOLD if col == TEAL else F_MONO, 15, WHITE if col == TEAL else MUTED, anchor="lm")
        if badge:
            c.pill(1502, ry, badge, size=11, pad_x=12, h=25, align="right")

    c.line(98, 592, 1502, 592, fill=GRID, width=1.2)
    # Prefill group SECOND
    c.text(98, 608, "PROMPT PREFILL (flat across 4K → 16K)", F_MONO_BOLD, 13, TEAL)
    max_pp = 200.0
    for tick in (0, 50, 100, 150, 200):
        tx = bx + bw * (tick / max_pp)
        c.line(tx, 630, tx, 768, fill=GRID, width=1.0)
        c.text(tx, 772, str(tick), F_MONO, 12, DIM, anchor="mt")
    c.text(bx + bw + 34, 772, "tok/s", F_MONO, 12, DIM)

    pp_groups = [
        ("PP4164 (4K context)", 176.6, 107.8, "+63.8%"),
        ("PP16384 (16K context)", 171.0, 104.5, "+63.6%"),
    ]
    for i, (lbl, v12, v10, badge) in enumerate(pp_groups):
        gy = 636 + i * 68
        c.text(bx - 24, gy + 22, lbl, F_SANS_BOLD, 16, WHITE, anchor="rm")
        w12 = bw * (v12 / max_pp)
        c.bar(bx, gy, w12, 24, fill=TEAL, r=5)
        c.text(bx + w12 + 12, gy + 12, f"{v12:.1f} tok/s", F_MONO_BOLD, 14, WHITE, anchor="lm")
        w10 = bw * (v10 / max_pp)
        c.bar(bx, gy + 30, w10, 20, fill=SLATE_BAR1, r=5)
        c.text(bx + w10 + 12, gy + 40, f"{v10:.1f} tok/s", F_MONO, 13, MUTED, anchor="lm")
        c.pill(1502, gy, badge, size=12, pad_x=14, h=25, align="right")

    c.footer("$ gwenedeg serve NemoChonk-Nano-95B-MXFP4.gguf --repack --draft mtp -G 3 --mtp-vocab 32768",
             "Pure C99 • Zero deps • Bit-exact")
    c.save("card6_mistral5_zen2.png")


if __name__ == "__main__":
    make_card1_qwen4_zen4()
    make_card2_q4t_haswell()
    make_card3_server_batching()
    make_card4_small_models()
    make_card5_overview()
    make_card6_mistral5_zen2()
