# AMD Ryzen 7 7700 8-Core Processor (zen4, avx512-vnni), 8 cores, 62.0 GiB

gwenedeg `a0596bf7a4b9`, 8 threads, 2026-12-09T15:27:53Z; read bandwidth {'1': 56.1, '4': 54.3, '8': 53.5, '16': 53.3} GB/s; disk {'seq_read_1m': {'mb_s': 6993.7, 'iops': 6670}, 'rand_read_4k_qd32': {'mb_s': 1356.9, 'iops': 331269}, 'rand_read_4k_qd1': {'mb_s': 92.5, 'iops': 22589}}

| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |
|---|---:|---:|---:|---:|---:|---:|
| qwen4-35b-iq4xs | 113.4 | 17.2 | 23.8 | 174.0 / 17.7 | 333.0 / 18.5 | 85.1 / 16.5 |
| qwen4-35b-iq3xxs | 97.0 | 16.1 | 22.4 | 166.2 / 16.6 | 317.6 / 17.3 | 79.9 / 15.5 |
| qwen38-27b-iq3s | 69.9 | 4.0 | 6.9 | 48.4 / 3.9 | 75.9 / 3.7 | — / — |
| qwen38-27b-q4km | 66.7 | 3.2 | 7.3 | 34.4 / 3.2 | 74.5 / 3.2 | — / — |
| qwen35-4b-q8 | 420.1 | 11.0 | — | 149.2 / 11.5 | 410.3 / 11.5 | — / — |
| qwen35-0.8b-q8 | 2372.7 | 59.2 | — | 904.8 / 60.1 | 2165.1 / 61.2 | — / — |
| qwen3-0.6b-q8 | 2672.0 | 72.3 | — | 1082.5 / 79.5 | 2386.0 / 78.7 | — / — |
