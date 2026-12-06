#!/usr/bin/env python3
"""Download pinned Qwen3 model files from Hugging Face and verify them.

Uses only the Python standard library. Revisions are pinned to fixed commits.
Every file is checked: LFS files by sha256, small files by their git blob sha1.
Interrupted downloads resume from the partial .part file.

Usage:
    scripts/download_models.py                 # default sets: hf q4km q8gguf
    scripts/download_models.py q8gguf          # pick sets explicitly (gwenedeg loads this GGUF directly)
    scripts/download_models.py family          # a group: the bigger Qwen3 models of Step 11 (~21 GB)
    scripts/download_models.py --list

Files go to models/<set-dir>/ (override with --dest or $GWENEDEG_MODELS).
Set $HF_TOKEN if you need authenticated access (not needed for these repos).
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# name: (repo, revision, dest subdir, [(path, size, kind, digest)])
#   kind "sha256" -> LFS sha256 of the content
#   kind "blob"   -> git blob sha1 ("blob <size>\0" + content)
SETS = {
    # Official bf16 weights + tokenizer: input for qwen3.c's Q8_0 export.
    "hf": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "Qwen3-0.6B", [
        ("LICENSE", 11343, "blob", "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
        ("README.md", 13965, "blob", "a50b19e76f5274f9ec99f5a5d99873dca5bff25e"),
        ("config.json", 726, "blob", "f5c3703b78ae2a478ae15b247e9f855e0ce2107b"),
        ("generation_config.json", 239, "blob", "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
        ("merges.txt", 1671853, "blob", "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
        ("tokenizer_config.json", 9732, "blob", "417d038a63fa3de29cfde265caedae14d1a58d92"),
        ("vocab.json", 2776833, "blob", "4783fe10ac3adce15ac8f358ef5462739852c569"),
        ("tokenizer.json", 11422654, "sha256", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        ("model.safetensors", 1503300328, "sha256", "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
    ]),
    # Q4_K_M GGUF (imatrix-calibrated by Unsloth); the official Qwen GGUF repo only has Q8_0.
    "q4km": ("unsloth/Qwen3-0.6B-GGUF", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", "Qwen3-0.6B-GGUF", [
        ("Qwen3-0.6B-Q4_K_M.gguf", 396705472, "sha256", "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"),
    ]),
    # Q5_K_M GGUF of the same repo (Q5_K + Q6_K tensors): the Q5_K kernels on a plain Qwen3 file (tests/check_models.py, models group)
    "q5km": ("unsloth/Qwen3-0.6B-GGUF", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", "Qwen3-0.6B-GGUF", [
        ("Qwen3-0.6B-Q5_K_M.gguf", 444415680, "sha256", "03c6e2127d155b89c21a512954010486b1e00e1a9eebdfad650d03b53ab4c74a"),
    ]),
    # Q8_0 GGUF from the same repo: gwenedeg loads it directly (no export step); also used by the tests
    # and for comparisons with GGUF-based engines.
    "q8gguf": ("unsloth/Qwen3-0.6B-GGUF", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", "Qwen3-0.6B-GGUF", [
        ("Qwen3-0.6B-Q8_0.gguf", 639447744, "sha256", "e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c"),
    ]),

    # Step 11: bigger models of the same architecture (Qwen3 dense: QK-norm, GQA 8 kv heads, head_dim
    # 128, NeoX RoPE, SwiGLU, vocab 151,936). GGUFs from Unsloth (imatrix Q4_K_M, as for 0.6B).
    # Qwen3-1.7B: 28 layers, dim 2048, 16 / 8 heads, ffn 6144, tied, RoPE theta 1e6.
    "1.7b-hf": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "Qwen3-1.7B", [
        ("LICENSE", 11343, "blob", "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
        ("README.md", 13963, "blob", "88aaef81cfe31bcdfe47203649a69ff12042826a"),
        ("config.json", 726, "blob", "044a86ecf7cb32238f3fae4184e55d354787edec"),
        ("generation_config.json", 239, "blob", "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
        ("merges.txt", 1671853, "blob", "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
        ("tokenizer_config.json", 9732, "blob", "417d038a63fa3de29cfde265caedae14d1a58d92"),
        ("vocab.json", 2776833, "blob", "4783fe10ac3adce15ac8f358ef5462739852c569"),
        ("tokenizer.json", 11422654, "sha256", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        ("model.safetensors.index.json", 25605, "blob", "986d7db875b47d21f68530f6baac038f1b297b39"),
        ("model-00001-of-00002.safetensors", 3441185608, "sha256", "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
        ("model-00002-of-00002.safetensors", 622329984, "sha256", "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
    ]),
    "1.7b-q8": ("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222", "Qwen3-1.7B-GGUF", [
        ("Qwen3-1.7B-Q8_0.gguf", 1834426944, "sha256", "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    ]),
    "1.7b-q4km": ("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222", "Qwen3-1.7B-GGUF", [
        ("Qwen3-1.7B-Q4_K_M.gguf", 1107409472, "sha256", "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    ]),
    # Qwen3-4B: 36 layers, dim 2560, 32 / 8 heads (q dim 4096 != dim), ffn 9728, tied, RoPE theta 1e6.
    "4b-q4km": ("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120", "Qwen3-4B-GGUF", [
        ("Qwen3-4B-Q4_K_M.gguf", 2497281312, "sha256", "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a"),
    ]),
    "4b-q8": ("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120", "Qwen3-4B-GGUF", [
        ("Qwen3-4B-Q8_0.gguf", 4280405792, "sha256", "eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d"),
    ]),
    # Qwen3-4B-Instruct-2507: the 4B shape, RoPE theta 5e6, 262,144 context, no thinking (own template).
    "4b-2507i-q4km": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "a06e946bb6b655725eafa393f4a9745d460374c9",
                      "Qwen3-4B-Instruct-2507-GGUF", [
        ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120, "sha256", "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    ]),
    # Qwen3-4B-Thinking-2507: as Instruct-2507, always thinking (template opens <think>). Not in "family".
    "4b-2507t-q4km": ("unsloth/Qwen3-4B-Thinking-2507-GGUF", "f40adb104d4d44aee52f398b60597c5866a973a3",
                      "Qwen3-4B-Thinking-2507-GGUF", [
        ("Qwen3-4B-Thinking-2507-Q4_K_M.gguf", 2497281152, "sha256", "ddd52e18200baab281c5c46f70d544ce4d4fe4846eab1608f2fff48a64554212"),
    ]),
    # Qwen3-8B: 36 layers, dim 4096, 32 / 8 heads, ffn 12288, untied classifier (output.weight).
    "8b-q4km": ("unsloth/Qwen3-8B-GGUF", "a6adef130ffb23ddaf1a62fec9dced968c9bc482", "Qwen3-8B-GGUF", [
        ("Qwen3-8B-Q4_K_M.gguf", 5027784512, "sha256", "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4"),
    ]),

    # Qwen3.5-0.8B: the hybrid architecture (GGUF qwen35: Gated DeltaNet + gated attention, partial RoPE), not
    # supported by gwenedeg yet: docs/qwen35.md. 24 layers, dim 1024, vocab 248,320, tied. The HF checkpoint
    # (bf16, with the vision tower and the MTP head) is the input of the goldens (.venv-hf5: transformers 5.x).
    "3.5-0.8b-hf": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "Qwen3.5-0.8B", [
        ("LICENSE", 11544, "blob", "f938136e3adacfd92be087f6e113b5d6d97f678f"),
        ("README.md", 61705, "blob", "5824f1761b2b3a55a2141a9a1172a7f92c7c2ad9"),
        ("config.json", 2907, "blob", "715f0448b9d38103211f0ad88bbb4d6e4f4be8c9"),
        ("chat_template.jinja", 7755, "blob", "0ef09f214eaa6d9bca297988afc1454b5827b2c7"),
        ("merges.txt", 3353259, "blob", "a494e019ca1502219fd0128658b979e5f05ae8e8"),
        ("tokenizer_config.json", 16709, "blob", "fae3ce993e07c092ad024dde45e592379fde91bb"),
        ("vocab.json", 6722759, "blob", "0aa0ce0658d60ac4a5d609f4eadb0e8e43514176"),
        ("tokenizer.json", 12807982, "sha256", "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("model.safetensors.index.json", 50900, "blob", "f691cefdb79d73270895ebd6d9594ddcecfc1838"),
        ("model.safetensors-00001-of-00001.safetensors", 1746942600, "sha256", "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"),
    ]),
    "3.5-0.8b-q8": ("unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-GGUF", [
        ("Qwen3.5-0.8B-Q8_0.gguf", 811843840, "sha256", "0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c"),
    ]),
    # Unsloth's Q4_K_M: Q4_K / Q6_K, plus Q5_K for attn_qkv and ssm_out of the linear layers, Q8_0 ssm_alpha / ssm_beta
    "3.5-0.8b-q4km": ("unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-GGUF", [
        ("Qwen3.5-0.8B-Q4_K_M.gguf", 532517120, "sha256", "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
    ]),
    # Unsloth's Q3_K_M (TODO G3, the Q3_K kernels): Q3_K attn_q / attn_k / attn_gate / ffn_gate / ffn_up (78 tensors, as
    # the 27B's Q3_K_M file), Q4_K / Q5_K for the rest, Q6_K token_embd (tied), Q8_0 ssm_alpha / ssm_beta
    "3.5-0.8b-q3km": ("unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-GGUF", [
        ("Qwen3.5-0.8B-Q3_K_M.gguf", 470167808, "sha256", "c49ad509cd0a3f8584c4eff50d84202336bf9475b8a724c89f4061687c1fb510"),
    ]),
    # Qwen3.5-4B: 32 layers (24 linear / 8 attention), dim 2560, ffn 9216, 16 / 4 attention heads, 16 key heads but
    # 32 value heads in the linear layers (nv = 2 nk: the GGUF's value heads are in llama.cpp's tiled order,
    # docs/qwen35.md), tied. The HF checkpoint (bf16, 9.3 GB, with the vision tower and MTP) is the input of
    # tests/ref_qwen35.py's HF golden (3.5-4b-hf: transformers' fp32 forward needs ~17 GB)
    "3.5-4b-hf": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "Qwen3.5-4B", [
        ("LICENSE", 11544, "blob", "f938136e3adacfd92be087f6e113b5d6d97f678f"),
        ("README.md", 77661, "blob", "7950a3aadf378cd13758097bc52f0ed849a59007"),
        ("config.json", 3161, "blob", "557d961b205319c6a7da5f757f565b69b3967b7d"),
        ("chat_template.jinja", 7756, "blob", "a585dec894e63da457d9440ec6aa7caa16d20860"),
        ("merges.txt", 3353259, "blob", "a494e019ca1502219fd0128658b979e5f05ae8e8"),
        ("tokenizer_config.json", 16710, "blob", "eda48d3e75a8e59a8479ee4ec8b37f76e711d9c1"),
        ("vocab.json", 6722759, "blob", "0aa0ce0658d60ac4a5d609f4eadb0e8e43514176"),
        ("tokenizer.json", 12807982, "sha256", "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("model.safetensors.index.json", 76196, "blob", "fddda6039f7c1d17260c9e923b8a72fd025d9a86"),
        ("model.safetensors-00001-of-00002.safetensors", 5329398688, "sha256", "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"),
        ("model.safetensors-00002-of-00002.safetensors", 3990429408, "sha256", "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"),
    ]),
    # Unsloth's Q8_0 (Q8_0 + F32 only, no MTP block)
    "3.5-4b-q8": ("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523", "Qwen3.5-4B-GGUF", [
        ("Qwen3.5-4B-Q8_0.gguf", 4482403488, "sha256", "10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1"),
    ]),
    # Qwen3.8-27B (qwen35, 64 layers + an MTP block, r = 3, untied; docs/notes/qwen38-speculative.md): Unsloth's Q4_K_M
    # (Q4_K / Q5_K / Q6_K / Q8_0, F32 ssm_alpha / ssm_beta), ~19 GB of RAM in gwenedeg; not main's UD-Q4_K_M (IQ types)
    "3.8-27b-q4km": ("unsloth/Qwen3.8-27B-GGUF", "4a03c640833598c0fb5ddd11e846135e906eb764", "Qwen3.8-27B-GGUF", [
        ("Qwen3.8-27B-Q4_K_M.gguf", 17106775008, "sha256", "7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"),
    ]),
    # Unsloth's Q3_K_M of the same commit (TODO G3: the agentic file at 96k context): Q3_K ffn_gate / ffn_up, attn_gate,
    # attention q / k and token_embd, Q4_K / Q5_K for the rest, Q6_K output, F32 ssm_alpha / ssm_beta; ~12.4 GiB of
    # weights in RAM (Q4_K_M: 15.3)
    "3.8-27b-q3km": ("unsloth/Qwen3.8-27B-GGUF", "4a03c640833598c0fb5ddd11e846135e906eb764", "Qwen3.8-27B-GGUF", [
        ("Qwen3.8-27B-Q3_K_M.gguf", 13818690528, "sha256", "7f3b845b563888ec3abc269474cf744bf703a7ce8766dbb7f696c63975facfd7"),
    ]),
    # ISTA-DASLab's GSQ-RCO IQ3_S mix of Qwen3.8-27B with its MTP block (blk.64): the file of the llama.cpp / ik_llama.cpp
    # comparisons and the production server (BENCHMARKS.md), 12.1 GB, 11.29 GiB of weights
    "3.8-27b-iq3s-mtp": ("ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF", "d562806dbafae37109975e970aae91b43e73b440",
                         "Qwen3.8-27B-GSQ-RCO-GGUF", [
        ("Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", 12120016960, "sha256", "58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f"),
    ]),
    # Qwen4-35B-A3B (qwen4exp, docs/models.md), Unsloth's 2-shard GGUFs: shard 1 the trunk (RAM), shard 2 the 11.5 GB
    # IQ4_NL Engram table (SSD-paged), the same file in both quants (download one, hard-link it into the other's directory)
    "q4e-35b-iq4xs": ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", "Qwen4-35B-A3B-GGUF", [
        ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464, "sha256", "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
        ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240, "sha256", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ]),
    "q4e-35b-iq3xxs": ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", "Qwen4-35B-A3B-GGUF", [
        ("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17214963808, "sha256", "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb"),
        ("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", 11520258240, "sha256", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ]),
    # Underdog Saluki 27B 1.0: Qwen3.8-27B (qwen35, 64 layers, no MTP block) as ISTA-DASLab's GSQ-RCO mix, retuned for
    # tool calling, 7.9 GB: Q2_K / IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / Q4_K matrices
    # (IQ1_M token_embd, IQ3_S output), Q8_0 ssm_alpha / ssm_beta (src/iquants.h). Text only (the mmproj files: not used)
    "saluki-27b": ("ConwayResearch/Underdog-Saluki-27B-1.0", "5acfd9218fa54731f237eea8b3243d430dd85a69", "Underdog-Saluki-27B-1.0-GGUF", [
        ("README.md", 4336, "blob", "15a7897d683d01537f625628b7890ed2f96933fa"),
        ("NOTICE", 590, "blob", "01ef7a81fcc94549b2ae466de36c5d42e6958fb1"),
        ("Underdog-Saluki-27B-1.0-IQ2-mix.gguf", 7898369152, "sha256", "4a673518b11b1c4445f9b9a9d3c40356f5ba39f6a6260dcb25f3fbfd475d9efb"),
    ]),
    # NariQ v1 3.0 bpw (nari-labs, 2026-11-20): Qwen3.8-27B trellis-coded (QTIP bitshift trellis, exllamav3's integer
    # grid; TRL2 .. TRL6 matrices with Hadamard sides, the classifier in 16 frequency bands, a 2-bit embedding), calibrated
    # on coding-agent traces; no MTP block; Apache-2.0. 10.1 GB, 9.4 GiB of weights in RAM (src/trellis.h, docs/nariq.md).
    # The 2.5 / 2.0 bpw files and the BF16 vision projector of the same repo: not used
    "nariq-27b": ("nari-labs/Qwen3.8-27B-NariQ-GGUF", "17886395feb8a752b5ca5f02ad0c25543950915e", "Qwen3.8-27B-NariQ-GGUF", [
        ("Qwen3.8-27B-NariQ-3.0bpw.gguf", 10123626592, "sha256", "1eaad934aa05579b8eba47ed9b26450392f9875fc2354efe8cfa8b29be8f4419"),
    ]),
}
DEFAULT_SETS = ["hf", "q4km", "q8gguf"]
# names that stand for several sets
GROUPS = {
    "family": ["q5km", "1.7b-q8", "1.7b-q4km", "1.7b-hf", "4b-q4km", "4b-q8", "4b-2507i-q4km", "8b-q4km"],
    "qwen35": ["3.5-0.8b-hf", "3.5-0.8b-q8", "3.5-0.8b-q4km", "3.5-0.8b-q3km"],
    "qwen35-4b": ["3.5-4b-q8", "3.5-4b-hf"],
    # scripts/rig_bench.py's models (~86 GB): make test's GGUFs, the small models, both 27B files, both Qwen4 quants
    "rig": ["q8gguf", "q4km", "3.5-0.8b-q8", "3.5-4b-q8", "3.8-27b-q4km", "3.8-27b-iq3s-mtp", "q4e-35b-iq4xs",
            "q4e-35b-iq3xxs"],
}
CHUNK = 1 << 20


def digest_of(path, kind, size):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "blob":
        h.update(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, part, size):
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "gwenedeg-download/1"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored Range: start over
            have = 0
        mode = "ab" if have else "wb"
        done, t0, last = have, time.time(), 0.0
        with open(part, mode) as out:
            while chunk := r.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                now = time.time()
                if sys.stderr.isatty() and now - last > 0.5:
                    rate = (done - have) / max(now - t0, 1e-6) / 1e6
                    print(f"\r    {done / 1e6:8.1f} / {size / 1e6:.1f} MB  {rate:6.1f} MB/s",
                          end="", file=sys.stderr, flush=True)
                    last = now
        if sys.stderr.isatty():
            print(file=sys.stderr)


def get_file(repo, rev, dest, path, size, kind, want, retries=3):
    target = dest / path
    if target.exists() and target.stat().st_size == size:
        if digest_of(target, kind, size) == want:
            print(f"  ok      {path} (already present)")
            return
        print(f"  BAD     {path}: checksum mismatch, re-downloading")
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)  # paths in a subdirectory of the repo (Qwen4's UD-*/)
    part = target.with_name(target.name + ".part")
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    for attempt in range(1, retries + 1):
        try:
            print(f"  fetch   {path} ({size / 1e6:.1f} MB)")
            fetch(url, part, size)
            if part.stat().st_size != size:
                raise IOError(f"size {part.stat().st_size} != expected {size}")
            got = digest_of(part, kind, size)
            if got != want:
                part.unlink()
                raise IOError(f"{kind} mismatch: got {got}, want {want}")
            part.rename(target)
            print(f"  ok      {path}")
            return
        except Exception as e:  # network errors, bad checksum
            print(f"  error   {path} (attempt {attempt}/{retries}): {e}", file=sys.stderr)
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", help=f"sets to fetch (default: {' '.join(DEFAULT_SETS)})")
    ap.add_argument("--dest", default=os.environ.get("GWENEDEG_MODELS", str(ROOT / "models")))
    ap.add_argument("--list", action="store_true", help="list available sets and exit")
    args = ap.parse_args()

    if args.list:
        for name, (repo, rev, sub, files) in SETS.items():
            total = sum(f[1] for f in files) / 1e6
            print(f"{name:14s} {repo}@{rev[:10]} -> {sub}/  ({total:.0f} MB)")
        for name, members in GROUPS.items():
            total = sum(f[1] for m in members for f in SETS[m][3]) / 1e6
            print(f"{name:14s} group: {' '.join(members)}  ({total:.0f} MB)")
        return
    names = [m for n in (args.sets or DEFAULT_SETS) for m in GROUPS.get(n, [n])]
    unknown = [n for n in names if n not in SETS]
    if unknown:
        ap.error(f"unknown set(s): {', '.join(unknown)} (see --list)")

    seen = {}  # digest -> a verified file: the same file in two sets (Qwen4's shard 2) is hard-linked, not fetched twice
    for name in names:
        repo, rev, sub, files = SETS[name]
        dest = Path(args.dest) / sub
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] {repo} @ {rev} -> {dest}")
        for path, size, kind, want in files:
            target = dest / path
            if not target.exists() and want in seen:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(seen[want], target)
                print(f"  link    {path} -> {seen[want]}")
            get_file(repo, rev, dest, path, size, kind, want)
            seen[want] = target
    print("done")


if __name__ == "__main__":
    main()
