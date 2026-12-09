# Qwen4 real-model smoke on an existing Zen 3 AVX2 server (2026-12-09)

`main` `1d5524c`, Qwen4-35B-A3B UD-IQ4_XS, 4 threads, `-Ofast -march=znver2`.
`gwenedeg serve --parallel 2 --draft mtp --kv-disk` on the real file:

- two requests genuinely overlapped (10.26 s) and matched the same requests alone;
- cached-prefix answer matched fresh prefill (740 cached tokens);
- KV-disk restore matched both fresh and cached answers;
- streaming and a real `get_weather` tool call passed; API key rejection was 401.

The dense-attention change in `1d5524c` restores the tool call that regressed to literal `[]` at `d856807`.
On the same host, the exact per-key softmax measured 32.1 / 22.3 tok/s prefill (916 / 2710 tokens) vs
36.8 / 25.6 for the incorrect tiled-softmax shortcut; correctness is kept, with the shared-KV optimization.
