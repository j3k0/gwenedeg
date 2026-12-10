#!/usr/bin/env python3
"""Generate publication-ready performance infographic cards (1600x900 @ 2x supersampling)
from bench/benchmarks.json for X/Twitter, GitHub README, and Hugging Face."""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
BENCH_PATH = REPO / "bench" / "benchmarks.json"
OUT_DIR = REPO / "docs" / "img"

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# Palette — dark slate editorial tech theme
BG_TOP = (11, 15, 25)
BG_BOT = (17, 24, 39)
CARD_BG = (22, 30, 46)
CARD_BORDER = (44, 58, 84)
GRID_LINE = (35, 47, 70)

TEXT_PRIMARY = (244, 247, 254)
TEXT_SECONDARY = (156, 173, 201)
TEXT_MUTED = (108, 126, 156)

# Engine colors
GW_COLOR = (20, 184, 166)      # Vibrant teal-emerald (Gwenedeg)
GW_GLOW = (45, 212, 191)
GW_SOFT = (18, 62, 68)

IK_COLOR = (100, 116, 139)     # Cool slate (ik_llama.cpp)
LLAMA_COLOR = (71, 85, 105)    # Darker slate (llama.cpp)
AMBER = (245, 158, 11)         # Highlight / reference
RED_BG = (69, 24, 34)
RED_BORDER = (185, 48, 68)
RED_TEXT = (252, 165, 165)

S = 2  # 2x supersampling: render at 3200x1800, downsample to 1600x900
W, H = 1600 * S, 900 * S


def fnt(path, size):
    return ImageFont.truetype(path, int(size * S))


def new_canvas():
    img = Image.new("RGB", (W, H), BG_TOP)
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        r = int(BG_TOP[0] * (1 - t) + BG_BOT[0] * t)
        g = int(BG_TOP[1] * (1 - t) + BG_BOT[1] * t)
        b = int(BG_TOP[2] * (1 - t) + BG_BOT[2] * t)
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    draw.rectangle([0, 0, W, 6 * S], fill=GW_COLOR)
    return img, draw


def rrect(draw, xy, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(
        [v * S for v in xy],
        radius=int(radius * S),
        fill=fill,
        outline=outline,
        width=int(width * S),
    )


def text_wh(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0]) / S, (bbox[3] - bbox[1]) / S


def draw_text(draw, x, y, text, font, fill=TEXT_PRIMARY, anchor="la"):
    draw.text((x * S, y * S), text, font=font, fill=fill, anchor=anchor)


def draw_pill(draw, x, y, text, bg, fg, border=None, px=12, py=5, size=14, mono=False):
    font = fnt(FONT_MONO_BOLD if mono else FONT_SANS_BOLD, size)
    tw, th = text_wh(draw, text, font)
    w = tw + 2 * px
    h = th + 2 * py + 2
    rrect(draw, (x, y, x + w, y + h), radius=h / 2, fill=bg, outline=border, width=1.2 if border else 0)
    draw_text(draw, x + w / 2, y + h / 2, text, font, fill=fg, anchor="mm")
    return w, h


def draw_header(draw, badge, title, subtitle):
    draw_text(draw, 64, 42, "GWENEDEG v0.6", fnt(FONT_MONO_BOLD, 18), fill=GW_GLOW)
    draw_pill(draw, 250, 36, badge, bg=GW_SOFT, fg=GW_GLOW, border=GW_COLOR, px=12, py=4, size=13, mono=True)
    draw_text(draw, 1536, 44, "fovea.cc/gwenedeg", fnt(FONT_MONO, 15), fill=TEXT_MUTED, anchor="ra")
    draw_text(draw, 64, 82, title, fnt(FONT_SANS_BOLD, 38), fill=TEXT_PRIMARY)
    draw_text(draw, 64, 134, subtitle, fnt(FONT_SANS, 18), fill=TEXT_SECONDARY)


def draw_footer(draw, left_cmd, right_text):
    y0 = 830
    draw.line([(64 * S, y0 * S), (1536 * S, y0 * S)], fill=CARD_BORDER, width=S)
    draw_text(draw, 64, 856, left_cmd, fnt(FONT_MONO, 15), fill=TEXT_SECONDARY, anchor="lm")
    draw_text(draw, 1536, 856, right_text, fnt(FONT_SANS, 15), fill=TEXT_MUTED, anchor="rm")


def save_card(img, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    final = img.resize((1600, 900), Image.Resampling.LANCZOS)
    final.save(out, "PNG", optimize=True)
    print(f"Wrote {out}")


def build_card1(data):
    img, draw = new_canvas()
    z4 = data["qwen4_zen4"]
    gw = z4["rows"][0]
    ik0 = z4["rows"][1]

    draw_header(
        draw,
        "CPU INFERENCE • ZEN 4",
        "Qwen4-35B-A3B on 30 GiB RAM — Pure CPU",
        "Same-box head-to-head • AMD EPYC Genoa (AVX-512 VNNI) • 12 threads • UD-IQ4_XS (19.2 GiB + SSD Engram)",
    )

    kpis = [
        (f"{gw['pp512_tok_s']:.0f} tok/s", f"Prefill (pp512) • Peak {gw['pp512_chunk_peak_tok_s']:.0f} tok/s", "+29% vs ik_llama.cpp", GW_GLOW),
        (f"{gw['tg128_plain_tok_s']:.1f} tok/s", "Decode @ 128K context (MTP)", f"{gw['mtp_accept_pct']:.1f}% draft accept", GW_GLOW),
        ("Fits 30 GiB", "Lossless VNNI tiled --repack", "ik_llama -rtr 1 OOMs", AMBER),
    ]
    kx = 64
    kw = 474
    for big, label, sub, accent in kpis:
        rrect(draw, (kx, 184, kx + kw, 310), radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
        draw_text(draw, kx + 24, 202, big, fnt(FONT_SANS_BOLD, 36), fill=accent)
        draw_text(draw, kx + 24, 250, label, fnt(FONT_SANS, 16), fill=TEXT_PRIMARY)
        draw_text(draw, kx + 24, 276, sub, fnt(FONT_MONO, 14), fill=TEXT_MUTED)
        kx += kw + 25

    rrect(draw, (64, 338, 1536, 796), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
    draw_text(draw, 96, 364, "Same-Host Throughput Comparison (higher is better)", fnt(FONT_SANS_BOLD, 20), fill=TEXT_PRIMARY)
    lx = 1040
    for col, lbl in [(GW_COLOR, "Gwenedeg --repack"), (IK_COLOR, "ik_llama.cpp (-rtr 0)")]:
        rrect(draw, (lx, 368, lx + 18, 386), radius=4, fill=col)
        draw_text(draw, lx + 26, 377, lbl, fnt(FONT_SANS, 15), fill=TEXT_SECONDARY, anchor="lm")
        lx += 225

    bar_x0 = 385
    bar_w = 900
    max_pp = 360.0

    for tick in [0, 100, 200, 300]:
        tx = bar_x0 + (tick / max_pp) * bar_w
        draw.line([(tx * S, 434 * S), (tx * S, 588 * S)], fill=GRID_LINE, width=S)
        draw_text(draw, tx, 594, f"{tick}", fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="mt")
    draw_text(draw, bar_x0 + bar_w, 594, "tok/s", fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="rt")

    draw_text(draw, 96, 408, "PROMPT PREFILL (~512 tokens)", fnt(FONT_MONO_BOLD, 14), fill=GW_GLOW)

    rows_pp = [
        ("Gwenedeg --repack", gw["pp512_tok_s"], GW_COLOR, "+29%", f"{gw['pp512_tok_s']:.1f} tok/s"),
        ("ik_llama.cpp (-rtr 0)", ik0["pp512_tok_s"], IK_COLOR, None, f"{ik0['pp512_tok_s']:.1f} tok/s"),
        ("ik_llama.cpp (-rtr 1)", None, None, "OOM-KILLED ON 30 GiB RAM", None),
    ]
    ry = 438
    for label, val, col, badge, vtxt in rows_pp:
        draw_text(draw, 368, ry + 18, label, fnt(FONT_SANS_BOLD if col == GW_COLOR else FONT_SANS, 16),
                  fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY, anchor="rm")
        if val is not None:
            w = max(8, (val / max_pp) * bar_w)
            rrect(draw, (bar_x0, ry, bar_x0 + w, ry + 36), radius=8, fill=col)
            draw_text(draw, bar_x0 + w + 14, ry + 18, vtxt,
                      fnt(FONT_MONO_BOLD if col == GW_COLOR else FONT_MONO, 17),
                      fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY, anchor="lm")
            if badge:
                tw, _ = text_wh(draw, vtxt, fnt(FONT_MONO_BOLD, 17))
                draw_pill(draw, bar_x0 + w + 26 + tw, ry + 5, badge, bg=GW_SOFT, fg=GW_GLOW, border=GW_COLOR, px=10, py=3, size=13, mono=True)
        else:
            draw_pill(draw, bar_x0, ry + 3, badge, bg=RED_BG, fg=RED_TEXT, border=RED_BORDER, px=14, py=5, size=14, mono=True)
        ry += 48

    draw.line([(96 * S, 624 * S), (1504 * S, 624 * S)], fill=GRID_LINE, width=S)

    max_tg = 45.0
    draw_text(draw, 96, 640, "TOKEN DECODE (128 tokens)", fnt(FONT_MONO_BOLD, 14), fill=GW_GLOW)

    rows_tg = [
        ("Gwenedeg (plain & 128K MTP)", gw["tg128_plain_tok_s"], GW_COLOR, "128K q8-dot KV", f"{gw['tg128_plain_tok_s']:.1f} tok/s"),
        ("ik_llama.cpp (-rtr 0, plain)", ik0["tg128_plain_tok_s"], IK_COLOR, None, f"{ik0['tg128_plain_tok_s']:.1f} tok/s"),
    ]
    ry = 670
    for label, val, col, badge, vtxt in rows_tg:
        draw_text(draw, 368, ry + 18, label, fnt(FONT_SANS_BOLD if col == GW_COLOR else FONT_SANS, 16),
                  fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY, anchor="rm")
        w = max(8, (val / max_tg) * bar_w)
        rrect(draw, (bar_x0, ry, bar_x0 + w, ry + 36), radius=8, fill=col)
        draw_text(draw, bar_x0 + w + 14, ry + 18, vtxt,
                  fnt(FONT_MONO_BOLD if col == GW_COLOR else FONT_MONO, 17),
                  fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY, anchor="lm")
        if badge:
            tw, _ = text_wh(draw, vtxt, fnt(FONT_MONO_BOLD, 17))
            draw_pill(draw, bar_x0 + w + 26 + tw, ry + 5, badge, bg=GW_SOFT, fg=GW_GLOW, border=GW_COLOR, px=10, py=3, size=13, mono=True)
        ry += 48

    draw_footer(
        draw,
        "$ docker run --rm -p 8080:8080 -v gwenedeg-models:/models jeko/gwenedeg serve qwen4-35b-a3b-q4t",
        "Pure C99 • Zero deps • Bit-exact",
    )
    save_card(img, "card1_qwen4_zen4.png")


def build_card2(data):
    img, draw = new_canvas()
    qual = data["q4t_quality"]["rows"]
    haswell = data["qwen4_haswell_avx2"]["rows"]

    draw_header(
        draw,
        "NATIVE Q4T-v1 FORMAT",
        "Q4T-v1: Half the KL Divergence, 0 ms MoE Repack",
        "Qwen4-35B-A3B • Lloyd-Max 4-bit MoE + Q8_0 trunk • 0-ULP bit-exact across AVX-512, AVX2 & scalar",
    )

    rrect(draw, (64, 184, 780, 796), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
    draw_text(draw, 96, 212, "Quantization Quality vs Q8_0 Reference", fnt(FONT_SANS_BOLD, 21), fill=TEXT_PRIMARY)
    draw_text(draw, 96, 244, "Beagle Ch.1 (590 tokens) • KL Divergence (lower is better)", fnt(FONT_SANS, 15), fill=TEXT_SECONDARY)

    rrect(draw, (96, 286, 748, 372), radius=12, fill=GW_SOFT, outline=GW_COLOR, width=1.2)
    draw_text(draw, 118, 304, "49% lower KL", fnt(FONT_SANS_BOLD, 28), fill=GW_GLOW)
    draw_text(draw, 355, 314, "than ISTA-DASLab IQ3_XXS", fnt(FONT_SANS_BOLD, 17), fill=TEXT_PRIMARY)
    draw_text(draw, 355, 340, "82.7% top-1 agreement • 0.9634 cosine sim", fnt(FONT_MONO, 14), fill=TEXT_SECONDARY)

    max_kl = 0.50
    bx = 100
    bw = 470
    ky = 414
    q_items = [
        ("Q4T-v1 (20.2 GiB)", qual[1]["kl_vs_q8"], GW_COLOR, f"KL {qual[1]['kl_vs_q8']:.3f}", f"PPL {qual[1]['ppl']:.2f}  •  Top-1 {qual[1]['top1_pct']:.1f}%"),
        ("IQ3_XXS (14.5 GiB)", qual[2]["kl_vs_q8"], IK_COLOR, f"KL {qual[2]['kl_vs_q8']:.3f}", f"PPL {qual[2]['ppl']:.2f}  •  Top-1 {qual[2]['top1_pct']:.1f}%"),
        ("Q8_0 ref (35.6 GiB)", 0.008, AMBER, "KL 0.000", f"PPL {qual[0]['ppl']:.2f}  •  Reference (100%)"),
    ]
    for name, val, col, ktxt, meta in q_items:
        draw_text(draw, bx, ky, name, fnt(FONT_SANS_BOLD if col == GW_COLOR else FONT_SANS, 17),
                  fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY)
        draw_text(draw, 744, ky, meta, fnt(FONT_MONO, 14), fill=TEXT_MUTED, anchor="ra")
        w = max(10, (val / max_kl) * bw)
        rrect(draw, (bx, ky + 30, bx + w, ky + 66), radius=8, fill=col)
        draw_text(draw, bx + w + 14, ky + 48, ktxt,
                  fnt(FONT_MONO_BOLD if col == GW_COLOR else FONT_MONO, 17),
                  fill=TEXT_PRIMARY if col == GW_COLOR else TEXT_SECONDARY, anchor="lm")
        ky += 116

    rrect(draw, (820, 184, 1536, 796), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
    draw_text(draw, 852, 212, "Same-Box Haswell AVX2 Decode", fnt(FONT_SANS_BOLD, 21), fill=TEXT_PRIMARY)
    draw_text(draw, 852, 244, "Xeon E5-1650 v3 (6C/12T, AVX2) • tg128 (higher is better)", fnt(FONT_SANS, 15), fill=TEXT_SECONDARY)

    rrect(draw, (852, 286, 1504, 372), radius=12, fill=GW_SOFT, outline=GW_COLOR, width=1.2)
    draw_text(draw, 874, 304, "11.7 tok/s", fnt(FONT_SANS_BOLD, 28), fill=GW_GLOW)
    draw_text(draw, 1072, 314, "Beats ik_llama.cpp on AVX2", fnt(FONT_SANS_BOLD, 17), fill=TEXT_PRIMARY)
    draw_text(draw, 1072, 340, "0 ms load-time repack • 4.50 bpw tiled", fnt(FONT_MONO, 14), fill=TEXT_SECONDARY)

    max_sp = 14.0
    rx = 856
    rw = 480
    sy = 414
    s_items = [
        ("Gwenedeg Native Q4T (0 ms repack)", haswell[2]["tg128_plain_tok_s"], GW_COLOR, "12T • fastest"),
        ("ik_llama.cpp IQ3_XXS (-rtr 1)", haswell[4]["tg128_plain_tok_s"], IK_COLOR, "6T best (5.3 @ 12T)"),
        ("Gwenedeg Q4T-v1 (MTP decode)", haswell[1]["tg128_mtp_tok_s"], (16, 145, 135), "12T • Q8_0 trunk"),
        ("Gwenedeg Q8_0 (--repack)", haswell[0]["tg128_plain_tok_s"], AMBER, "12T • 35.6 GiB"),
    ]
    for name, val, col, note in s_items:
        is_top = (col == GW_COLOR)
        draw_text(draw, rx, sy, name, fnt(FONT_SANS_BOLD if is_top else FONT_SANS, 16),
                  fill=TEXT_PRIMARY if is_top else TEXT_SECONDARY)
        draw_text(draw, 1500, sy, note, fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="ra")
        w = max(10, (val / max_sp) * rw)
        rrect(draw, (rx, sy + 28, rx + w, sy + 60), radius=8, fill=col)
        draw_text(draw, rx + w + 14, sy + 44, f"{val:.1f} tok/s",
                  fnt(FONT_MONO_BOLD if is_top else FONT_MONO, 17),
                  fill=TEXT_PRIMARY if is_top else TEXT_SECONDARY, anchor="lm")
        sy += 92

    draw_footer(
        draw,
        "Model: huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF",
        "fovea.cc/gwenedeg • github.com/j3k0/gwenedeg",
    )
    save_card(img, "card2_q4t_quality_speed.png")


def build_card3(data):
    img, draw = new_canvas()
    srv = data["qwen38_27b_server"]["metrics"]

    draw_header(
        draw,
        "MULTI-CLIENT SERVING • 32K CTX",
        "Built for Real CPU Serving: Up to 6.9× Faster at 32K",
        "Qwen3.8-27B IQ3_S (12.1 GB) • AMD EPYC Genoa (Zen 4), 14 threads • Continuous batching + MTP + q8-dot KV",
    )

    rrect(draw, (64, 184, 1536, 796), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
    draw_text(draw, 96, 212, "Decode Throughput by Workload (tok/s, higher is better)", fnt(FONT_SANS_BOLD, 20), fill=TEXT_PRIMARY)
    lx = 930
    for col, lbl in [(GW_COLOR, "Gwenedeg"), (IK_COLOR, "ik_llama.cpp"), (LLAMA_COLOR, "llama.cpp")]:
        rrect(draw, (lx, 216, lx + 18, 234), radius=4, fill=col)
        draw_text(draw, lx + 26, 225, lbl, fnt(FONT_SANS, 15), fill=TEXT_SECONDARY, anchor="lm")
        lx += 180

    picked = [
        ("4-Client Aggregate\n(thinking off)", srv[3], "3.0× vs ik  •  4.9× vs llama"),
        ("1-Client Decode\n(thinking off)", srv[1], "1.9× vs ik  •  4.3× vs llama"),
        ("32K Session Follow-Up\n(cached prefix)", srv[5], "6.9× vs ik  •  3.8× vs llama"),
        ("32K Session Cold Turn\n(long context)", srv[4], "5.5× vs ik  •  3.7× vs llama"),
    ]

    bar_x0 = 360
    bar_w = 780
    max_v = 28.0

    for tick in [0, 5, 10, 15, 20, 25]:
        tx = bar_x0 + (tick / max_v) * bar_w
        draw.line([(tx * S, 268 * S), (tx * S, 748 * S)], fill=GRID_LINE, width=S)
        draw_text(draw, tx, 758, f"{tick}", fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="mt")
    draw_text(draw, bar_x0 + bar_w, 758, "tok/s", fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="rt")

    gy = 282
    for title_lines, m, speedup in picked:
        lines = title_lines.split("\n")
        draw_text(draw, 340, gy + 24, lines[0], fnt(FONT_SANS_BOLD, 17), fill=TEXT_PRIMARY, anchor="rm")
        draw_text(draw, 340, gy + 48, lines[1], fnt(FONT_SANS, 14), fill=TEXT_MUTED, anchor="rm")

        bars = [
            (m["gwenedeg"], GW_COLOR, True),
            (m["ik_llama"], IK_COLOR, False),
            (m["llama_cpp"], LLAMA_COLOR, False),
        ]
        by = gy
        for val, col, is_gw in bars:
            w = max(8, (val / max_v) * bar_w)
            h = 26 if is_gw else 20
            rrect(draw, (bar_x0, by, bar_x0 + w, by + h), radius=6, fill=col)
            vtxt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
            draw_text(draw, bar_x0 + w + 12, by + h / 2, f"{vtxt} tok/s" if is_gw else vtxt,
                      fnt(FONT_MONO_BOLD if is_gw else FONT_MONO, 15 if is_gw else 13),
                      fill=TEXT_PRIMARY if is_gw else TEXT_MUTED, anchor="lm")
            if is_gw:
                draw_pill(draw, 1265, by - 1, speedup, bg=GW_SOFT, fg=GW_GLOW, border=GW_COLOR, px=12, py=4, size=13, mono=True)
            by += h + 6

        gy += 118

    draw_footer(
        draw,
        "Bit-exact across batch shapes, chunk sizes & thread counts • OpenAI-compatible HTTP server",
        "fovea.cc/gwenedeg • github.com/j3k0/gwenedeg",
    )
    save_card(img, "card3_server_batching.png")


def build_card4(data):
    """Small Q8_0 models on 8-core Zen 4 (Ryzen 7 7700) — prefill comparison."""
    img, draw = new_canvas()
    # Pull from rig_sweep Zen 4 (Ryzen 7 7700, 8T) if present, else fallback to verified numbers
    zen4_models = {}
    for rig in data.get("rig_sweep", {}).get("rigs", []):
        if "7700" in rig.get("cpu", ""):
            for m in rig.get("models", []):
                zen4_models[m["id"]] = m
            break

    def get_pp(mid, default_gw, default_ik, default_ll):
        m = zen4_models.get(mid)
        if not m:
            return default_gw, default_ik, default_ll
        gw = m.get("gwenedeg", {}).get("prefill_tok_s", default_gw)
        ik = m.get("ik_llama", {}).get("pp512_tok_s", default_ik)
        ll = m.get("llama_cpp", {}).get("pp512_tok_s", default_ll)
        return gw, ik, ll

    m06 = get_pp("qwen3-0.6b-q8", 2672.0, 2386.0, 1082.5)
    m08 = get_pp("qwen35-0.8b-q8", 2372.7, 2165.1, 904.8)
    m4b = get_pp("qwen35-4b-q8", 420.1, 410.3, 149.2)

    draw_header(
        draw,
        "SMALL Q8_0 • 8-CORE RYZEN",
        "2,670+ tok/s Prefill on an 8-Core CPU",
        "AMD Ryzen 7 7700 (Zen 4, AVX-512 VNNI) • 8 threads • Same-box prompt prefill (~512 tokens, Q8_0)",
    )

    rrect(draw, (64, 184, 1536, 796), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
    draw_text(draw, 96, 212, "Prompt Prefill Speed by Model (tok/s, higher is better)", fnt(FONT_SANS_BOLD, 20), fill=TEXT_PRIMARY)

    lx = 930
    for col, lbl in [(GW_COLOR, "Gwenedeg v0.6"), (IK_COLOR, "ik_llama.cpp"), (LLAMA_COLOR, "llama.cpp")]:
        rrect(draw, (lx, 216, lx + 18, 234), radius=4, fill=col)
        draw_text(draw, lx + 26, 225, lbl, fnt(FONT_SANS, 15), fill=TEXT_SECONDARY, anchor="lm")
        lx += 190

    # Each model gets its own normalized scale (relative to its own max) so 4B isn't squashed next to 0.6B!
    rows = [
        ("Qwen3-0.6B", "Q8_0 • 639 MB", m06, 2800.0, f"{m06[0]/m06[2]:.1f}× vs llama  •  +{(m06[0]/m06[1]-1)*100:.0f}% vs ik"),
        ("Qwen3.5-0.8B", "Q8_0 • 812 MB", m08, 2800.0, f"{m08[0]/m08[2]:.1f}× vs llama  •  +{(m08[0]/m08[1]-1)*100:.0f}% vs ik"),
        ("Qwen3.5-4B", "Q8_0 • 4.5 GB (own scale)", m4b, 480.0, f"{m4b[0]/m4b[2]:.1f}× vs llama  •  +{(m4b[0]/m4b[1]-1)*100:.0f}% vs ik"),
    ]

    bar_x0 = 350
    bar_w = 740
    gy = 286
    for idx, (name, sub, vals, max_v, badge) in enumerate(rows):
        if idx == 2:
            draw.line([(96 * S, (gy - 22) * S), (1504 * S, (gy - 22) * S)], fill=GRID_LINE, width=S)
        draw_text(draw, 330, gy + 28, name, fnt(FONT_SANS_BOLD, 20), fill=TEXT_PRIMARY, anchor="rm")
        draw_text(draw, 330, gy + 56, sub, fnt(FONT_MONO, 13), fill=TEXT_MUTED, anchor="rm")

        bars = [
            (vals[0], GW_COLOR, True),
            (vals[1], IK_COLOR, False),
            (vals[2], LLAMA_COLOR, False),
        ]
        by = gy
        for val, col, is_gw in bars:
            w = max(12, (val / max_v) * bar_w)
            h = 30 if is_gw else 22
            rrect(draw, (bar_x0, by, bar_x0 + w, by + h), radius=6, fill=col)
            vtxt = f"{val:,.0f} tok/s" if is_gw else f"{val:,.0f}"
            draw_text(draw, bar_x0 + w + 14, by + h / 2, vtxt,
                      fnt(FONT_MONO_BOLD if is_gw else FONT_MONO, 16 if is_gw else 14),
                      fill=TEXT_PRIMARY if is_gw else TEXT_MUTED, anchor="lm")
            if is_gw:
                draw_pill(draw, 1230, by + 1, badge, bg=GW_SOFT, fg=GW_GLOW, border=GW_COLOR, px=12, py=4, size=13, mono=True)
            by += h + 8
        gy += 162

    draw_footer(
        draw,
        "$ docker run --rm -it -v gwenedeg-models:/models jeko/gwenedeg qwen3-0.6b -i \"Hello!\"",
        "fovea.cc/gwenedeg • github.com/j3k0/gwenedeg",
    )
    save_card(img, "card4_small_models_zen4.png")


def build_card5(data):
    """Bento overview card for X thread #1 / GitHub social preview."""
    img, draw = new_canvas()

    draw_header(
        draw,
        "PURE C99 • ZERO DEPS • MIT",
        "Gwenedeg v0.6 — Fast, Bit-Exact CPU Inference",
        "Plain C99 (libc + libm + pthreads) for Qwen4, Qwen3 / 3.5 / 3.8 & Inkling-2 • Single portable binary & Docker image",
    )

    tiles = [
        ("306 tok/s", "Qwen4-35B-A3B Prefill", "Lossless 11-format VNNI/AVX2 --repack.\nFits 30 GiB RAM where ik_llama -rtr 1 OOMs.", GW_GLOW),
        ("Up to 6.9×", "Multi-Client & 32K Serving", "Continuous batching + 8/4-bit KV cache +\ndisk KV persistence (--kv-disk) on CPU.", GW_GLOW),
        ("Exact MTP", "Speculative Decoding", "Built-in MTP head (Qwen4 & Qwen3.8) or\nprompt lookup — bit-identical to plain decode.", GW_GLOW),
        ("Q4T-v1", "49% Lower KL, 0 ms Repack", "Experimental 4.50 bpw pre-tiled format:\n1-instruction vpshufb unpack, 11.7 tok/s AVX2.", AMBER),
        ("Bit-Exact", "Deterministic Within Build", "Same logits across thread counts, prefill\nchunk sizes (-b 1 == -b 64), and batching.", GW_GLOW),
        ("1 Command", "Self-Dispatching Docker", "Auto-detects AVX-512 BF16 / VNNI / AVX2 /\nSSE4.2 & auto-downloads models on startup.", GW_GLOW),
    ]

    cols = 3
    tw = 474
    th = 278
    gap_x = 25
    gap_y = 26
    x0 = 64
    y0 = 196

    for idx, (kicker, title, desc, accent) in enumerate(tiles):
        c = idx % cols
        r = idx // cols
        tx = x0 + c * (tw + gap_x)
        ty = y0 + r * (th + gap_y)
        rrect(draw, (tx, ty, tx + tw, ty + th), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1.2)
        # Subtle top accent pill line
        rrect(draw, (tx + 26, ty + 24, tx + 74, ty + 29), radius=2, fill=accent)
        draw_text(draw, tx + 26, ty + 46, kicker, fnt(FONT_SANS_BOLD, 34), fill=accent)
        draw_text(draw, tx + 26, ty + 100, title, fnt(FONT_SANS_BOLD, 20), fill=TEXT_PRIMARY)
        dy = ty + 140
        for line in desc.split("\n"):
            draw_text(draw, tx + 26, dy, line, fnt(FONT_SANS, 15), fill=TEXT_SECONDARY)
            dy += 26

    draw_footer(
        draw,
        "$ docker run --rm -p 8080:8080 -v gwenedeg-models:/models jeko/gwenedeg serve qwen4-35b-a3b-q4t",
        "fovea.cc/gwenedeg • github.com/j3k0/gwenedeg",
    )
    save_card(img, "card5_overview_bento.png")


def main():
    with open(BENCH_PATH) as f:
        data = json.load(f)
    build_card1(data)
    build_card2(data)
    build_card3(data)
    build_card4(data)
    build_card5(data)


if __name__ == "__main__":
    main()
