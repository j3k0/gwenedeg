#!/usr/bin/env python3
"""Generate src/ui_html.h and meta/gwenedeg_meta/ui.html from src/ui.html."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "ui.html"
OUT_H = ROOT / "src" / "ui_html.h"
OUT_META = ROOT / "meta" / "gwenedeg_meta" / "ui.html"


def main() -> None:
    data = SRC.read_bytes()
    OUT_META.write_bytes(data)

    lines = [
        "/* Auto-generated from src/ui.html by scripts/gen_ui.py — do not edit by hand. */",
        "#ifndef GWENEDEG_UI_HTML_H",
        "#define GWENEDEG_UI_HTML_H",
        "#include <stddef.h>",
        f"static const size_t gwenedeg_ui_html_len = {len(data)}u;",
        "static const unsigned char gwenedeg_ui_html[] = {",
    ]
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append("#endif")
    OUT_H.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {OUT_H.relative_to(ROOT)} and {OUT_META.relative_to(ROOT)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
