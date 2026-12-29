# Gwenedeg: Qwen3 inference in C on the CPU (the gwenedeg binary and library: src/*.c, derived from qwen3.c;
# modules: README.md, Architecture)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
# macOS (Apple clang): no OpenMP needed (threads.h's pthread pool; OpenMP is only used with
# -DGWENEDEG_NO_POOL), -O3 -ffast-math = gcc's -Ofast (deprecated in clang). -ffp-contract=on after it:
# -ffast-math's fp-contract=fast is also a backend option that fuses a * b + c into an FMA across
# statements and functions whatever the source says, so the exact functions (RQ_FP_EXACT, the
# arithmetic definitions of kquants.h / the attention) would round differently in each build
CC      = clang
CFLAGS  ?= -O3 -ffast-math -ffp-contract=on -Wno-overriding-option -mcpu=native
DBGFLAGS ?= -g -O0
else
CC      = gcc
# Upstream qwen3.c's `openmp` target without -fopenmp: threads.h's pthread pool runs the parallel regions, OpenMP
# is only used with -DGWENEDEG_NO_POOL (build that with CFLAGS="-Ofast -fopenmp -march=native -DGWENEDEG_NO_POOL"),
# so the binaries need only glibc (libc, libm and its libmvec), not libgomp
CFLAGS  ?= -Ofast -march=native
DBGFLAGS ?= -g -O0
endif
CPPFLAGS += -D_FILE_OFFSET_BITS=64
LDLIBS  += -lm -lpthread

# the library modules (gwenedeg.h) and the CLI; each module is its own translation unit, all numeric code
# of the forward passes is in forward.c (docs/library.md)
# (json: model.c reads the loop adapter's JSON config since qwen4exp; without it here, every test program that links
# only $(LIB) fails to link and make test stops before its first check)
LIB = model gguf forward tokenizer sampler chat threads spec seqfile json
# gwenedeg serve (an OpenAI-compatible HTTP server; serve.h): linked into the gwenedeg binary, not part of the library
SRV = constrain http engine serve tools chat_ink chat_m5
HDR = $(filter-out src/ui_html.h,$(wildcard src/*.h))
Q8  = models/Qwen3-0.6B-q8.bin
B   = build

.PHONY: all debug generic portable clean test test-isa test-vnni test-cc-major test-models bench bench-prefill models kq-neon-test iq-neon-test iq-repack-test iq3s-avx2-test q8-avx2-test q4f16-test q4t-security-test q4e-simd-test mxfp4-test m5-chat-test m5-synth-test iq-gemm-test iq64-test moe-test moe-bench ink-moe-test v4h-bench flat-bench api-test tools-test ink-chat-test ink-load-test ink-parse-test ink-serve-check ink-api-test ink-shape-test bench-batch bench-verify long-ctx bench-long bench-mtp ink-bench spec-sweep teacher-force mem-probe bf16dp-test FORCE

all: gwenedeg

# objects per build flavour: $(B)/native (CFLAGS), $(B)/generic (+ -DGWENEDEG_GENERIC), $(B)/debug
# (DBGFLAGS); a .flags stamp per flavour rebuilds its objects when the flags change
$(B)/native/.flags: FORCE
	@mkdir -p $(@D); f='$(CC) $(CFLAGS) $(CPPFLAGS)'; echo "$$f" | cmp -s - $@ || echo "$$f" > $@
$(B)/generic/.flags: FORCE
	@mkdir -p $(@D); f='$(CC) $(CFLAGS) $(CPPFLAGS) -DGWENEDEG_GENERIC'; echo "$$f" | cmp -s - $@ || echo "$$f" > $@
$(B)/debug/.flags: FORCE
	@mkdir -p $(@D); f='$(CC) $(DBGFLAGS) $(CPPFLAGS)'; echo "$$f" | cmp -s - $@ || echo "$$f" > $@

$(B)/native/%.o: src/%.c $(HDR) $(B)/native/.flags
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@
$(B)/generic/%.o: src/%.c $(HDR) $(B)/generic/.flags
	$(CC) $(CFLAGS) $(CPPFLAGS) -DGWENEDEG_GENERIC -c $< -o $@
$(B)/debug/%.o: src/%.c $(HDR) $(B)/debug/.flags
	$(CC) $(DBGFLAGS) $(CPPFLAGS) -c $< -o $@

$(B)/native/serve.o $(B)/generic/serve.o $(B)/debug/serve.o: src/ui_html.h

gwenedeg: $(LIB:%=$(B)/native/%.o) $(SRV:%=$(B)/native/%.o) $(B)/native/cli.o
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

gwenedeg-debug: $(LIB:%=$(B)/debug/%.o) $(SRV:%=$(B)/debug/%.o) $(B)/debug/cli.o
	$(CC) $(DBGFLAGS) $^ $(LDLIBS) -o $@

# Same flags, but the generic C kernels instead of the AVX-512 VNNI ones (kernels_avx512.h);
# `make test` checks that both give bit-identical logits. (On a CPU without AVX-512 VNNI,
# plain `make` already builds the generic kernels: the selection is at compile time.)
gwenedeg-generic: $(LIB:%=$(B)/generic/%.o) $(SRV:%=$(B)/generic/%.o) $(B)/generic/cli.o
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

debug: gwenedeg-debug

# the library API test (tests/api_test.c; make test runs it on each model)
$(B)/api_test: tests/api_test.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

# the same on the generic kernels (make test compares the batched passes' digests with the native build's)
$(B)/api_test-generic: tests/api_test.c src/gwenedeg.h $(LIB:%=$(B)/generic/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) -DGWENEDEG_GENERIC $< $(LIB:%=$(B)/generic/%.o) $(LDLIBS) -o $@

api-test: $(B)/api_test $(B)/api_test-generic

# gwenedeg serve's tool call parser and Python-style JSON (tests/tools_test.c; no model; make test runs it, group server)
$(B)/tools_test: tests/tools_test.c src/serve.h src/json.h $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o $(LDLIBS) -o $@

tools-test: $(B)/tools_test

# Inkling-2's chat template renderer vs the jinja2 goldens (tests/ink_chat_test.c, tests/golden/inkling/chat_golden.json; no model)
$(B)/ink_chat_test: tests/ink_chat_test.c src/serve.h src/json.h $(B)/native/tools.o $(B)/native/chat_ink.o $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o $(B)/native/chat_ink.o $(LDLIBS) -o $@

ink-chat-test: $(B)/ink_chat_test
	$(B)/ink_chat_test tests/golden/inkling/chat_golden.json

# Mistral 5 / NemoChonk MXFP4 kernel test, chat template + reply parser unit test, and synthetic end-to-end suite
$(B)/mxfp4_test: tests/kernels/mxfp4_test.c src/q4e.h src/q4e_kern.h src/q4e_repack.h src/iq_grids.h src/internal.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< -lm -o $@

mxfp4-test: $(B)/mxfp4_test
	$(B)/mxfp4_test

$(B)/m5_chat_test: tests/m5_chat_test.c src/serve.h src/json.h $(B)/native/tools.o $(B)/native/chat_m5.o $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o $(B)/native/chat_m5.o $(LDLIBS) -o $@

m5-chat-test: $(B)/m5_chat_test
	$(B)/m5_chat_test

m5-synth-test: gwenedeg gwenedeg-generic $(B)/m5_chat_test
	python3 tests/test_m5_synth.py

# the inkling2_loop loader on report-np.md's tiny GGUFs (skipped if absent), with generated negative cases
# Inkling-2's reply parser (tests/ink_parse_test.c; a tokenizer-only model with the real vocabulary)
$(B)/ink_parse_test: tests/ink_parse_test.c src/serve.h src/json.h $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o $(B)/native/chat_ink.o $(B)/native/chat_m5.o $(B)/native/engine.o
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(B)/native/tools.o $(B)/native/chat_ink.o $(B)/native/chat_m5.o $(B)/native/engine.o $(B)/native/constrain.o $(LDLIBS) -o $@

ink-parse-test: $(B)/ink_parse_test
	$(B)/ink_parse_test /var/tmp/inkedeg-tok/synth/ink-tok.gguf

# Inkling-2's library API regressions (tests/ink_api_test.c: rq_forward_batch's RQ_LOGITS_LAST / ALL with a caller's
# out -- engine.c's per-segment fallback samples it -- and the seqfile refusal), on the tiny fixtures that are present
$(B)/ink_api_test: tests/ink_api_test.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

ink-api-test: $(B)/ink_api_test
	@set -e; f=""; \
	if [ -f build/ink_ref/tiny.gguf ]; then d=build/ink_ref; else d=/var/tmp/inkedeg-ref-hf/tiny-out; fi; \
	for m in tiny tiny2 tiny_q8 tiny_bf16; do [ -f "$$d/$$m.gguf" ] && f="$$f $$d/$$m.gguf"; done; \
	[ -f build/ink_chat/tiny-chat.gguf ] && f="$$f build/ink_chat/tiny-chat.gguf"; \
	if [ -z "$$f" ]; then echo "ink-api-test: SKIP (no Inkling fixtures: run tests/ink_ref/make_tiny.sh)"; \
	else OMP_NUM_THREADS=2 $(B)/ink_api_test $$f; fi

# The Inkling pass's shape-dependent scratch on synthetic configs (tests/ink_shape_cases.py): a projection plan wider
# than the 400-entry task list the phase used to fill (a stack overflow on the worker thread before it was indexed
# from the count) and more mix states than the cap-sized score scratch (a heap overflow for -c 8 on 32 layers with one
# block each; the scratch is max(cap, maxb + 1) now). The fixtures are generated from the tiny GGUF's metadata.
ink-shape-test: $(B)/ink_api_test gwenedeg
	@set -e; src=build/ink_ref/tiny.gguf; [ -f $$src ] || src=/var/tmp/inkedeg-ref-hf/tiny-out/tiny.gguf; \
	if [ ! -f $$src ]; then echo "ink-shape-test: SKIP (no tiny.gguf: run tests/ink_ref/make_tiny.sh)"; exit 0; fi; \
	mkdir -p $(B)/ink_shape; \
	if [ ! -f $(B)/ink_shape/manyprj.gguf ] || [ ! -f $(B)/ink_shape/manyblocks.gguf ]; then \
	    python3 -I tests/ink_shape_cases.py $$src $(B)/ink_shape; fi; \
	OMP_NUM_THREADS=2 $(B)/ink_api_test $(B)/ink_shape/manyprj.gguf $(B)/ink_shape/manyblocks.gguf --cap 8; \
	for c in badffn:MoE badscale:"weight scale"; do \
	    f=$${c%%:*}; want=$${c#*:}; \
	    if ./gwenedeg $(B)/ink_shape/$$f.gguf --load-only >$(B)/ink_shape/$$f.log 2>&1; then \
	        echo "ink-shape-test: $$f.gguf loaded: the load-time check did not fire"; exit 1; fi; \
	    grep -q "$$want" $(B)/ink_shape/$$f.log || { echo "ink-shape-test: $$f.gguf: unexpected message:"; \
	        cat $(B)/ink_shape/$$f.log; exit 1; }; done; \
	for b in 1 5; do \
	    OMP_NUM_THREADS=2 ./gwenedeg $(B)/ink_shape/manyprj.gguf -c 64 -m logits --ids 1,2,3,5,7 -b $$b -o $(B)/ink_shape/mp-$$b.bin >/dev/null 2>&1; \
	    OMP_NUM_THREADS=2 ./gwenedeg $(B)/ink_shape/manyblocks.gguf -c 8 -m logits --ids 1,2,3,5,7 -b $$b -o $(B)/ink_shape/mb-$$b.bin >/dev/null 2>&1; done; \
	cmp $(B)/ink_shape/mp-1.bin $(B)/ink_shape/mp-5.bin && cmp $(B)/ink_shape/mb-1.bin $(B)/ink_shape/mb-5.bin && \
	    echo "ink-shape-test: both configs' -b 1 and -b 5 logits identical, and the two malformed ones refused at load"

# the Inkling chat e2e (tests/ink_serve_check.py: the tiny-chat fixture, serve + the CLI)
ink-serve-check: gwenedeg gwenedeg-generic
	OMP_NUM_THREADS=2 tests/ink_serve_check.py --generic ./gwenedeg-generic

$(B)/ink_load_test: tests/ink_load_test.c src/internal.h src/inkling_model.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

ink-load-test: $(B)/ink_load_test
	tests/ink_load_test.sh

# the batched decode benchmark (tests/bench_batch.c; scripts/bench_batch.sh)
$(B)/bench_batch: tests/bench_batch.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

bench-batch: $(B)/bench_batch

# the verify-pass benchmark (tests/bench_verify.c: an r-row segment of one sequence vs one decode step vs r decode rows)
$(B)/bench_verify: tests/bench_verify.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

bench-verify: $(B)/bench_verify

# the long-context driver of tests/check_long.py (tests/long_ctx.c: tokenize a file, logits at given positions, the
# verify / decode paths there, greedy generation after ~100k tokens), on both kernel sets
$(B)/long_ctx: tests/long_ctx.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@
$(B)/long_ctx-generic: tests/long_ctx.c src/gwenedeg.h $(LIB:%=$(B)/generic/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) -DGWENEDEG_GENERIC $< $(LIB:%=$(B)/generic/%.o) $(LDLIBS) -o $@

long-ctx: $(B)/long_ctx $(B)/long_ctx-generic

# the long-context timing tool (tests/bench_long.c: decode, verify segments and a prefill chunk at 16k-96k positions
# on a sequence filled with synthetic KV / state values, rq_seq_fill_synthetic: no prefill of the context; TODO G0 (b))
$(B)/bench_long: tests/bench_long.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

bench-long: $(B)/bench_long

# Inkling-2 decode / prefill timing on the real file (tests/ink_bench.c: one row per decode pass, then a prefill chunk)
$(B)/ink_bench: tests/ink_bench.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

ink-bench: $(B)/ink_bench

# the MTP drafter's costs (tests/bench_mtp.c: a guess, the catch-up rows and the prompt's share at 1k-96k positions on a
# full-width synthetic file, tests/make_synth_wide.py; TODO S9w)
$(B)/bench_mtp: tests/bench_mtp.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

bench-mtp: $(B)/bench_mtp

# the speculative settings x prompts in one process (tests/spec_sweep.c: the model, its MTP view and a draft model loaded
# once; one JSON line per run, the outputs checked against plain decoding's; scripts/s9_gate.sh for the 27B, TODO S9d)
$(B)/spec_sweep: tests/spec_sweep.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

spec-sweep: $(B)/spec_sweep

# draft predictions teacher-forced on long token streams (tests/teacher_force.c: the argmax and its probability at given
# positions; scripts/lookup_accept.py draft, TODO G0 (c))
$(B)/teacher_force: tests/teacher_force.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

teacher-force: $(B)/teacher_force

# the load-time memory estimate vs the measured RSS, the page cache after the load (tests/mem_probe.c; Linux)
$(B)/mem_probe: tests/mem_probe.c src/gwenedeg.h $(LIB:%=$(B)/native/%.o)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@

mem-probe: $(B)/mem_probe

# vdpbf16ps vs the definition of the bf16 dot-product attention (tests/bf16dp_test.c: edge cases, random lanes, the
# conversions; -emu: the AVX-512 kernel's emulation for CPUs without AVX512_BF16); make test runs both (group kv).
# Not -Ofast: its finite-math-only folds isnan() and its no-signed-zeros the reference's zeros (the test sets MXCSR)
# --repack's kernel test (tests/kernels/iq_repack_test.c; make test runs it: tests/check_models.py iq_synth_run)
$(B)/iq_repack_test: tests/kernels/iq_repack_test.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< -o $@
$(B)/bf16dp_test: tests/bf16dp_test.c src/kernels_avx512.h src/kvtype.h src/gwenedeg.h
	@mkdir -p $(@D)
	$(CC) -O2 -march=native $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/bf16dp_test-emu: tests/bf16dp_test.c src/kernels_avx512.h src/kvtype.h src/gwenedeg.h
	@mkdir -p $(@D)
	$(CC) -O2 -march=native $(CPPFLAGS) -mno-avx512bf16 $< $(LDLIBS) -o $@

bf16dp-test: $(B)/bf16dp_test $(B)/bf16dp_test-emu
	$(B)/bf16dp_test && $(B)/bf16dp_test-emu

# NEON kernels (kernels_neon.h: K-quants, Q8_0) vs the generic ones, on random data: bit-identical
kq-neon-test: tests/kernels/kq_neon_test.c src/kernels_neon.h src/kquants.h
	$(CC) $(CFLAGS) $< -o tests/kernels/kq_neon_test && tests/kernels/kq_neon_test

# NEON kernels of Q2_K and the i-quants (iquants.h: iqn_*) vs the generic iq_dot, on random blocks: bit-identical
# (tests/kernels/iq_neon_test -b [nb]: single-thread ns per weight, NEON and generic)
iq-neon-test: tests/kernels/iq_neon_test.c src/kernels_neon.h src/iquants.h src/iq_grids.h src/kquants.h
	$(CC) $(CFLAGS) $< -o tests/kernels/iq_neon_test && tests/kernels/iq_neon_test

# --repack's layouts (iquants.h: IQ3_XXS / IQ3_S as 4-bit codes) vs the base types, AVX-512 build, on random blocks:
# bit-identical (tests/kernels/iq_repack_test -b [k]: single-thread ns per weight, base vs repacked)
iq-repack-test: tests/kernels/iq_repack_test.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	$(CC) $(CFLAGS) $< -o tests/kernels/iq_repack_test && tests/kernels/iq_repack_test

# AVX2 + F16C IQ3_S / IQ3_S_R kernels (iquants.h, ink_kern.h) vs the generic definitions, built with -march=znver2
# so AVX2 is exercised even on AVX-512 hosts (build/iq3s_avx2_test -b [k]: single-thread ns/weight benchmark)
$(B)/iq3s_avx2_test: tests/kernels/iq3s_avx2_test.c src/iquants.h src/ink_kern.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) -Ofast -march=znver2 $(CPPFLAGS) $< $(LDLIBS) -o $@
iq3s-avx2-test: $(B)/iq3s_avx2_test
	$(B)/iq3s_avx2_test

# Q8A: the AVX2 Q8_0 kernels (src/kernels_avx2.h) == forward.c's dot_q8, bit for bit (exact folds, x = -128 too)
$(B)/q8_0_avx2_test: tests/kernels/q8_0_avx2_exact_test.c src/kernels_avx2.h
	@mkdir -p $(@D)
	$(CC) -Ofast -march=znver2 -mno-avx512f $(CPPFLAGS) $< -o $@
q8-avx2-test: $(B)/q8_0_avx2_test
	$(B)/q8_0_avx2_test

# Native Q4_0 / Q4_1 / F16 standard-model kernels: native, AVX2 and scalar definitions, bit-exact
$(B)/q4f16_test: tests/kernels/q4f16_test.c src/q4f16_kern.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/q4f16_test_avx2: tests/kernels/q4f16_test.c src/q4f16_kern.h
	@mkdir -p $(@D)
	$(CC) -O3 -mavx2 -mfma -mf16c -mno-avx512f $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/q4f16_test_generic: tests/kernels/q4f16_test.c src/q4f16_kern.h
	@mkdir -p $(@D)
	$(CC) -O3 -DGWENEDEG_GENERIC $(CPPFLAGS) $< $(LDLIBS) -o $@
q4f16-test: $(B)/q4f16_test $(B)/q4f16_test_avx2 $(B)/q4f16_test_generic
	$(B)/q4f16_test
	$(B)/q4f16_test_avx2
	$(B)/q4f16_test_generic

# Qwen4 (qwen4exp) SIMD INT8 kernels (src/q4e_kern.h) for all 17 quant types: AVX-512 VNNI + AVX2 INT8 vs FP32 ref
$(B)/q4e_simd_test_avx512: tests/kernels/q4e_simd_test.c src/q4e_kern.h src/q4e_repack.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/q4e_simd_test_avx2: tests/kernels/q4e_simd_test.c src/q4e_kern.h src/q4e_repack.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -mavx2 -mfma -mf16c -mno-avx512f $(CPPFLAGS) $< $(LDLIBS) -o $@
q4e-simd-test: $(B)/q4e_simd_test_avx512 $(B)/q4e_simd_test_avx2
	$(B)/q4e_simd_test_avx512
	$(B)/q4e_simd_test_avx2

# Q4T SIMD-native pre-tiled 4-bit format (src/q4t_kern.h): AVX-512 VNNI + AVX2 bit-exact tests & benchmarks vs q4e_kern.h
$(B)/q4t_bench_avx512: tests/kernels/q4t_bench.c src/q4t_kern.h src/q4e_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -march=native -ffp-contract=off -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/q4t_bench_avx2: tests/kernels/q4t_bench.c src/q4t_kern.h src/q4e_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
q4t-test: $(B)/q4t_bench_avx512 $(B)/q4t_bench_avx2
	$(B)/q4t_bench_avx512 --test
	$(B)/q4t_bench_avx2 --test

$(B)/q4t_security_test: tests/kernels/q4t_security_test.c src/q4t_kern.h
	@mkdir -p $(@D)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(CPPFLAGS) $< $(LDLIBS) -o $@
q4t-security-test: $(B)/q4t_security_test
	ASAN_OPTIONS=detect_leaks=0 $(B)/q4t_security_test
q4t-bench: $(B)/q4t_bench_avx512 $(B)/q4t_bench_avx2
	$(B)/q4t_bench_avx512 --bench
	$(B)/q4t_bench_avx2 --bench

# Streaming multi-threaded GGUF -> native Q4T converter
$(B)/convert_q4t: tools/convert_q4t.c src/q4t_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -march=native -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
convert-q4t: $(B)/convert_q4t

# Q3T SIMD-native pre-tiled 3-bit format (src/q3t_kern.h): AVX-512 VNNI + AVX2 bit-exact tests & benchmarks
$(B)/q3t_bench_avx512: tests/kernels/q3t_bench.c src/q3t_kern.h src/q4t_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -march=native -ffp-contract=off -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
$(B)/q3t_bench_avx2: tests/kernels/q3t_bench.c src/q3t_kern.h src/q4t_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
q3t-test: $(B)/q3t_bench_avx512 $(B)/q3t_bench_avx2
	$(B)/q3t_bench_avx512 --test
	$(B)/q3t_bench_avx2 --test
q3t-bench: $(B)/q3t_bench_avx512 $(B)/q3t_bench_avx2
	$(B)/q3t_bench_avx512 --bench
	$(B)/q3t_bench_avx2 --bench

# Streaming multi-threaded GGUF -> native Q3T converter
$(B)/convert_q3t: tools/convert_q3t.c src/q3t_kern.h src/q4t_kern.h src/kquants.h src/iquants.h src/iq_grids.h
	@mkdir -p $(@D)
	$(CC) -O3 -march=native -fopenmp $(CPPFLAGS) $< $(LDLIBS) -o $@
convert-q3t: $(B)/convert_q3t

# the prefill GEMM of Q2_K and the i-quants (iquants.h: iqx_gemm_item) vs iq_rows and iq_dot, AVX-512 build, on random
# blocks: bit-identical (tests/kernels/iq_gemm_test -b [TYPES [NB [D [K]]]]: the micro-benchmark, OMP_NUM_THREADS threads)
$(B)/iq_gemm_test: tests/kernels/iq_gemm_test.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -fopenmp $< -o $@
iq-gemm-test: $(B)/iq_gemm_test
	$(B)/iq_gemm_test
# IQ4_NL and Q2_0 (iquants.h: 64-value super-blocks, k % 64; INK.2): dequantization, generic definition, GEMV / small-batch
# kernels and the tiled GEMM, bit-identical, on random blocks (tests/kernels/iq64_test.c; OMP_NUM_THREADS threads)
$(B)/iq64_test: tests/kernels/iq64_test.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -fopenmp $< -o $@
iq64-test: $(B)/iq64_test
	$(B)/iq64_test
# (-O2 -march=native -ffp-contract=off, not -Ofast: the harness states the op's pieces and its references as literal
# expressions, which -Ofast (or -O2's default ffp-contract=fast) would fuse in the *test's* copy and the op's pinned
# attribute would not. The engine's -Ofast builds are covered by ink_fwd_check.py and compare_bins.sh.)
# The MoE FFN op (src/moe.h, INK.3): the knobs, the pieces, the expert rows' preparation (F32 / BF16 / Q8_0 and
# IQ4_NL / Q2_0 / IQ3_S / IQ3_XXS / IQ4_XS), and the three paths' bit-exactness (-b 1 == -b nb, 1-3 threads) on its
# own harness, then the same op against tests/moe_test.py's numpy reference (OMP_NUM_THREADS threads)
$(B)/moe_test: tests/moe_test.c src/moe.h src/threads.c src/threads.h src/kquants.h src/iquants.h src/iq_grids.h \
		src/kernels_avx512.h src/kernels_neon.h
	@mkdir -p $(@D)
	$(CC) -O2 -march=native -ffp-contract=off $(CPPFLAGS) -Wno-parentheses -DMOE_REAL_KERNELS $< src/threads.c $(LDLIBS) -o $@
$(B)/moe_ink_test: tests/moe_ink_test.c src/moe.h src/inkling_model.h src/internal.h $(LIB:%=$(B)/native/%.o)
	@mkdir -p $(@D)
	$(CC) -O2 $(CPPFLAGS) -Wno-parentheses $< $(LIB:%=$(B)/native/%.o) $(LDLIBS) -o $@
ink-moe-test: $(B)/moe_ink_test
	OMP_NUM_THREADS=4 $(B)/moe_ink_test
moe-test: $(B)/moe_test
	OMP_NUM_THREADS=4 $(B)/moe_test $(B)/moe_dump.txt
	python3 -I tests/moe_test.py $(B)/moe_dump.txt $(B)/moe_test
	@echo "moe_test: 1..4 threads, harness only"
	@for t in 1 2 3 4; do OMP_NUM_THREADS=$$t $(B)/moe_test >/dev/null || exit 1; done
	@echo "moe_test: PASS"
# The old per-row Inkling FFN path (dequantize every weight row, dot it in fp32: what src/inkling.h's ink_moe did)
# against the shared op, on Inkling's expert types and shapes (dim 2304, expert ffn 1152, top-8 of 64, Q2_0 +
# IQ4_NL and IQ3_S + IQ4_NL blocks): seconds per batch at 1 / 8 / 32 / 128 rows, one thread and four
moe-bench: $(B)/moe_test
	OMP_NUM_THREADS=4 $(B)/moe_test --bench
# the V4H prototype kernels (docs/v4h.md) vs their scalar definition, and their micro-benchmark against IQ3_S/r and
# IQ4_XS (build/v4h_bench -b [NB [D [K [REPS]]]], OMP_NUM_THREADS threads); AVX-512 VNNI only, not part of make test
$(B)/v4h_bench: tests/kernels/v4h_bench.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -ffp-contract=off -fopenmp $< -o $@
v4h-bench: $(B)/v4h_bench
	$(B)/v4h_bench
# flat activations (one scale per 256) for the i-quants and the K-quants (docs/v4h.md sections 10-12): rows and tiled
# kernels vs their generic definition for every type, and the micro-benchmarks against today's kernels
# (build/flat_bench -b [NB [D [K [REPS]]]], K-quants: -kb)
$(B)/flat_bench: tests/kernels/flat_bench.c src/kernels_avx512.h src/iquants.h src/iq_grids.h src/kquants.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -fopenmp $< -o $@
flat-bench: $(B)/flat_bench
	$(B)/flat_bench

generic: gwenedeg-generic

# Multi-ISA portable x86-64 Linux binary: embeds 4 stripped ISA tiers (v2, v3, v4-vnni, v4-bf16) into a tiny
# x86-64-v2 launcher (src/portable.c) that live-detects the host CPU via __builtin_cpu_supports() and fexecve()s
# the matching tier from an anonymous memfd (zero disk writes, zero hot-path dispatch overhead).
PORTABLE_TIERS = v2 v3 v4-vnni v4-bf16
PORTABLE_FLAGS_v2      = -Ofast -march=x86-64-v2
PORTABLE_FLAGS_v3      = -Ofast -march=x86-64-v3
PORTABLE_FLAGS_v4-vnni = -Ofast -march=x86-64-v4 -mavx512vnni -mavx512vbmi -mavx512vbmi2
PORTABLE_FLAGS_v4-bf16 = -Ofast -march=x86-64-v4 -mavx512vnni -mavx512vbmi -mavx512vbmi2 -mavx512bf16

define PORTABLE_TIER_RULES
$(B)/portable/$(1)/.flags: FORCE
	@mkdir -p $$(@D); f='$$(CC) $$(PORTABLE_FLAGS_$(1)) $$(CPPFLAGS)'; echo "$$$$f" | cmp -s - $$@ || echo "$$$$f" > $$@
$(B)/portable/$(1)/serve.o: src/ui_html.h
$(B)/portable/$(1)/%.o: src/%.c $$(HDR) $(B)/portable/$(1)/.flags
	$$(CC) $$(PORTABLE_FLAGS_$(1)) $$(CPPFLAGS) -c $$< -o $$@
$(B)/portable/gwenedeg-$(1): $$(LIB:%=$(B)/portable/$(1)/%.o) $$(SRV:%=$(B)/portable/$(1)/%.o) $(B)/portable/$(1)/cli.o
	$$(CC) $$(PORTABLE_FLAGS_$(1)) $$^ $$(LDLIBS) -o $$@
	strip -s $$@
endef
$(foreach t,$(PORTABLE_TIERS),$(eval $(call PORTABLE_TIER_RULES,$(t))))

gwenedeg-portable: src/portable.c $(PORTABLE_TIERS:%=$(B)/portable/gwenedeg-%)
	$(CC) -O2 -march=x86-64-v2 -mno-avx -Wall -Wextra \
		-DPORTABLE_V2=$(B)/portable/gwenedeg-v2 \
		-DPORTABLE_V3=$(B)/portable/gwenedeg-v3 \
		-DPORTABLE_V4_VNNI=$(B)/portable/gwenedeg-v4-vnni \
		-DPORTABLE_V4_BF16=$(B)/portable/gwenedeg-v4-bf16 \
		src/portable.c -o $@
	strip -s $@

portable: gwenedeg-portable

clean:
	rm -rf gwenedeg gwenedeg-debug gwenedeg-generic gwenedeg-portable gwenedeg-debug.dSYM tests/kernels/kq_neon_test tests/kernels/iq_neon_test $(B)

# (run_tests.sh builds gwenedeg and gwenedeg-generic itself, in parallel)
test-isa:
	@if echo | $(CC) $(CFLAGS) -dM -E - 2>/dev/null | grep -q __AVX512F__; then echo avx512; \
	 elif echo | $(CC) $(CFLAGS) -dM -E - 2>/dev/null | grep -q __AVX2__; then echo avx2; else echo generic; fi

test-vnni:
	@if echo | $(CC) $(CFLAGS) -dM -E - 2>/dev/null | grep -q __AVX512VNNI__; then echo yes; else echo no; fi

test-cc-major:
	@$(CC) -dumpfullversion -dumpversion | cut -d. -f1

test:
	@if [ -f tests/run_tests.sh ]; then bash tests/run_tests.sh; else echo "no tests yet"; fi

# the bigger Qwen3 models (tests/check_models.py, group models): every downloaded family file, minutes
test-models:
	@bash tests/run_tests.sh --models

# Standalone supervisor tests (install first: python3 -m venv meta/.venv && meta/.venv/bin/pip install -e ./meta)
meta-test:
	PYTHONPATH=meta meta/.venv/bin/python -m unittest discover -s meta/tests -v

bench: gwenedeg
	scripts/bench_qwen3c.sh

bench-prefill: gwenedeg
	scripts/bench_prefill.sh

# Makes .venv if it is missing (scripts/setup_venv.sh: CPU-only torch, transformers, numpy), downloads ~2.6 GB
# (Qwen3-0.6B: the HF weights, the Q8_0 and Q4_K_M GGUF files) and runs qwen3.c's exporter; only if the Q8_0 model is missing.
models:
	@if [ -f $(Q8) ]; then echo "$(Q8) present, nothing to do"; \
	else { [ -x .venv/bin/python ] || scripts/setup_venv.sh; } && scripts/download_models.py && scripts/export_q8.sh; fi
