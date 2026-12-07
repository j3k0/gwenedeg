# AMD Ryzen 7 3700X 8-Core Processor (zen2, avx2), 8 cores, 125.7 GiB

*Q8_0 on AVX2: measured before `cfbf0ca`; re-measure before quoting as current.*

gwenedeg `4c951671f938`, 8 threads, 2026-12-07T08:12:13Z; read bandwidth {'1': 23.3, '4': 36.8, '8': 34.7, '16': 32.9} GB/s; disk {'seq_read_1m': {'mb_s': 6485.7, 'iops': 6185}, 'rand_read_4k_qd32': {'mb_s': 798.9, 'iops': 195036}, 'rand_read_4k_qd1': {'mb_s': 61.6, 'iops': 15044}}

| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |
|---|---:|---:|---:|---:|---:|---:|
| qwen4-35b-iq4xs | 48.1 | 10.5 | 14.5 | 71.7 / 10.4 | 107.9 / 11.3 | 39.0 / 10.2 |
| qwen4-35b-iq3xxs | 46.8 | 9.6 | 13.1 | 70.0 / 9.9 | 101.7 / 11.0 | 40.8 / 9.4 |
| qwen38-27b-iq3s | 14.4 | 2.4 | 4.3 | 14.8 / 2.1 | 16.6 / 2.6 | — / — |
| qwen38-27b-q4km | 15.6 | 2.0 | 4.7 | 14.7 / 2.0 | 16.5 / 2.1 | — / — |
| qwen35-4b-q8 | 24.6 | 6.8 | — | 67.9 / 7.0 | 102.8 / 7.3 | — / — |
| qwen35-0.8b-q8 | 167.6 | 34.7 | — | 402.3 / 35.8 | 604.0 / 37.9 | — / — |
| qwen3-0.6b-q8 | 178.6 | 42.2 | — | 472.1 / 50.4 | 679.4 / 47.4 | — / — |
