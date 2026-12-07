# AMD Ryzen 9 5950X 16-Core Processor (zen3, avx2), 16 cores, 125.7 GiB

*Q8_0 on AVX2: measured before `cfbf0ca`; re-measure before quoting as current.*

gwenedeg `45883a4aa2b1`, 16 threads, 2026-12-07T04:32:11Z; read bandwidth {'1': 36.3, '4': 40.4, '8': 39.3, '16': 38.3, '32': 36.9} GB/s; disk {'seq_read_1m': {'mb_s': 6877.5, 'iops': 6559}, 'rand_read_4k_qd32': {'mb_s': 993.0, 'iops': 242439}, 'rand_read_4k_qd1': {'mb_s': 61.1, 'iops': 14915}}

| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |
|---|---:|---:|---:|---:|---:|---:|
| qwen4-35b-iq4xs | 92.0 | 12.0 | 16.0 | 128.8 / 11.5 | 225.6 / 12.2 | 68.5 / 11.5 |
| qwen4-35b-iq3xxs | 80.2 | 11.7 | 15.5 | 125.6 / 11.3 | 212.5 / 12.1 | 63.0 / 11.5 |
| qwen38-27b-iq3s | 31.0 | 2.7 | 4.7 | 32.6 / 3.0 | 39.3 / 3.1 | — / — |
| qwen38-27b-q4km | 30.9 | 2.2 | 5.0 | 29.1 / 2.2 | 39.2 / 2.3 | — / — |
| qwen35-4b-q8 | 53.5 | 7.3 | — | 137.1 / 7.7 | 228.7 / 8.0 | — / — |
| qwen35-0.8b-q8 | 346.2 | 38.1 | — | 780.6 / 41.3 | 1306.5 / 42.4 | — / — |
| qwen3-0.6b-q8 | 348.9 | 47.9 | — | 982.8 / 54.9 | 1460.3 / 56.0 | — / — |
