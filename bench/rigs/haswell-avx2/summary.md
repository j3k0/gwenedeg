# Intel(R) Xeon(R) CPU E5-1650 v3 @ 3.50GHz (intel, avx2), 6 cores, 251.6 GiB

gwenedeg `675a37a31f93`, 6 threads, 2026-12-07T20:47:23Z; read bandwidth {'1': 14.6, '4': 45.3, '6': 46.7, '8': 42.5, '12': 44.2} GB/s; disk {'error': 'fio not installed'}

| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |
|---|---:|---:|---:|---:|---:|---:|
| qwen35-0.8b-q8 | 125.7 | 40.2 | — | — / — | — / — | — / — |
| qwen3-0.6b-q8 | 137.6 | 37.3 | — | — / — | — / — | — / — |
