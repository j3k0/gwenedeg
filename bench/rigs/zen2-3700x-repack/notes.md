# Notes: zen2-3700x-repack (2026-12-09)

Supplemental Ryzen 7 3700X auction box for JC's `--repack` correction. Same engine code as the final sweep,
with benchmark-harness commit `f5c070b` enabling `--repack` for every Qwen4 CLI measurement. 8 physical cores,
AVX2, 62.7 GiB RAM, NVMe, gcc 14.2. Steps run: `hw,models,build,gwenedeg`; no duplicate full suite or server run.

- Build: zero warnings; `q4e-simd-test` 21/21 + 21/21.
- IQ4_XS warm ~512 prefill: 53.3 un-repacked → **86.5 tok/s repacked (1.62×)**; cold 39.3 → 82.2 (2.09×);
  2,389-token QSA 38.7 → 54.1 (1.40×). Decode 10.4 → 10.1, unchanged within noise.
- IQ3_XXS warm ~512: 50.3 → **87.0 (1.73×)**; cold 40.5 → 82.1 (2.03×); QSA 37.5 → 55.0 (1.47×).
- Baseline and repack runs used separate fresh 3700X boxes. Their data is kept separate from the cross-engine table.
- Q4T-v1 was optional and was not re-measured. Existing Zen 4 repack/Q4T numbers remain unchanged.
- Box fetched and cancelled. `gwenedeg.json`, `build.json`, `hw.json`, `models.json` and all logs are local.
