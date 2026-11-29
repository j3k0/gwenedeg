#!/usr/bin/env python3
"""Compare gwenedeg's tokenizer with the HF reference ids (run once the inkling2 pre-tokenizer exists in C).
usage: python3 -I check_c.py GWENEDEG_BIN MODEL.gguf OUT_DIR [--jobs 4] [--show 5]
Calls `GWENEDEG_BIN MODEL -m tokenize -i TEXT` per case (argv: cases with NUL or > 120 KiB are skipped;
the 64 KiB file pieces are fine). The tokenize mode only needs the metadata, but mmaps the file.
The model must carry Inkling-2's REAL vocabulary (the 11 GB file, or the tokenizer-only fixture
build/.../ink-tok.gguf made by ink_tok_make_gguf.py). The chat fixture of tests/ink_chat_make_model.py
has a synthetic byte-only vocabulary (its ids are the text's bytes): its ids do not match HF's, by design."""
import json, subprocess, sys, concurrent.futures as cf
bin_, model, out = sys.argv[1:4]
jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 4
show = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 5
cases = json.load(open(out + '/corpus.json')); exp = json.load(open(out + '/expected_ids.json'))
def run(i):
    s = cases[i]['text']
    if '\0' in s or len(s.encode()) > 120000: return i, None
    p = subprocess.run([bin_, model, '-m', 'tokenize', '-i', s], capture_output=True)
    return i, [int(x) for x in p.stdout.split()] if p.returncode == 0 else 'ERR ' + p.stderr.decode(errors='replace')[-200:]
bad = skipped = 0
with cf.ThreadPoolExecutor(jobs) as ex:
    for i, got in ex.map(run, range(len(cases))):
        if got is None: skipped += 1; continue
        if got != exp[i]:
            bad += 1
            if bad <= show: print('MISMATCH', cases[i]['name'], repr(cases[i]['text'])[:80], str(got)[:120], exp[i][:30])
print(len(cases) - skipped, 'cases checked,', skipped, 'skipped,', bad, 'mismatches')
sys.exit(1 if bad else 0)
