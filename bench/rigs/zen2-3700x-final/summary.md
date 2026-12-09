# AMD Ryzen 7 3700X 8-Core Processor (zen2, avx2), 8 cores, 62.7 GiB

gwenedeg `a0596bf7a4b9`, 8 threads, 2026-12-09T21:41:41Z; read bandwidth {'1': 23.1, '4': 36.1, '8': 34.1, '16': 32.6} GB/s; disk {'seq_read_1m': {'mb_s': 3202.8, 'iops': 3054}, 'rand_read_4k_qd32': {'mb_s': 728.8, 'iops': 177925}, 'rand_read_4k_qd1': {'mb_s': 73.1, 'iops': 17852}}

| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |
|---|---:|---:|---:|---:|---:|---:|
| qwen4-35b-iq4xs | 53.3 | 10.4 | 13.1 | 70.3 / 10.0 | 106.2 / 11.0 | 39.3 / 10.0 |
| qwen4-35b-iq3xxs | 50.3 | 9.6 | 12.8 | 68.5 / 9.6 | 99.7 / 10.7 | 40.5 / 9.2 |
| qwen38-27b-iq3s | 14.0 | 2.4 | 4.2 | 14.5 / 2.1 | 16.3 / 2.5 | — / — |
| qwen38-27b-q4km | 15.3 | 2.0 | 4.6 | 14.3 / 1.9 | 16.2 / 2.0 | — / — |
| qwen35-4b-q8 | 40.2 | 6.8 | — | 66.3 / 6.8 | 101.3 / 7.2 | — / — |
| qwen35-0.8b-q8 | 261.4 | 34.7 | — | 403.2 / 35.5 | 598.2 / 37.3 | — / — |
| qwen3-0.6b-q8 | 273.3 | 42.1 | — | 469.4 / 50.0 | 668.2 / 47.3 | — / — |
