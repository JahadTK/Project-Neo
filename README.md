# Project Neo

![Project Neo](docs/images/neo-cover.png)

Project Neo is a CUDA inference engine for one model on one card: Qwen4-35B-A3B on a single Tesla P100 16 GB. It
was written from scratch for sm_60 and for this model's GGUF; it does not link ggml or llama.cpp (one ggml header
is borrowed for the quantized block layouts). Every weight the GPU multiplies sits in VRAM (14.03 GB, plus 0.49 GB for the MTP draft block). It serves one conversation
at a time through an OpenAI-compatible server.

The model file is ISTA-DASLab's GSQ-RCO **IQ3_XXS** build
([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
Apache 2.0): 3.25 bits per weight on average, a per-tensor mix of IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16 and F32 chosen by GSQ + RCO. ISTA reports 100.2% of the BF16 model's task
average. The model's 20B-parameter n-gram table (41 GB, BF16, used exactly as released) stays in system memory or on
the SSD and is read one row per token; it never takes VRAM. The token embedding (BF16, 1 GB) stays in system memory
too.

The environment switches and binaries (`SOLO_*`, `solo_cli`, `solo_server.py`) still carry the project's early name;
renaming them is a later change.

## Results

All numbers are from one Tesla P100-PCIE-16GB at stock clocks (1328 MHz, 175 W limit), tokens per second.

![Project Neo against llama.cpp on the same card](docs/images/neo-speed.png)

| test | Project Neo | llama.cpp d264076 | ratio |
| --- | ---: | ---: | ---: |
| writing, fresh text | 102.2 | 44.4 | 2.3x |
| code edits (a .py file repeated with a change) | 156.0 | 57.7 | 2.7x |
| doc edits (a .md file repeated with a change) | 165.1 | 62.0 | 2.7x |
| reading a 38.8K-token prompt | 937 | 395 | 2.4x |
| writing after the long read | 88.1 | 33.1 | 2.7x |
| reading a 2K / 8K-token prompt | 847 / 946 | 522 / 506 | 1.6x / 1.9x |

llama.cpp is upstream commit d264076 on the same card with the same model file, built for sm_60 with CUDA 12.6, with
its MTP drafting on (`bench/llama_ref.sh`). Project Neo drafts with the model's MTP block and with n-gram lookup.
Drafted tokens are accepted only when they match the model's own choice, but draft windows add up their floating-point
sums in a different order from single-token decoding, partly in half precision, so greedy text can occasionally differ
from a run without drafting.

### One card against two

![One Tesla P100 against two](docs/images/neo-vs-2card.png)

For context, the same tests on two 2-card engines, each tensor-split over two P100s:

| test | Project Neo, 1 card | [TK-P100](https://github.com/JahadTK/TK-P100), 2 cards | [Scream-P100](https://github.com/Megla123/Scream-P100) q4e, 2 cards |
| --- | ---: | ---: | ---: |
| writing, fresh text | 102.2 | 149.6 | 158.4 |
| code / doc edits | 156.0 / 165.1 | 308 / 333 | 321 / 339 |
| reading a 38.8K-token prompt | 937 | 1884 | 2116 |
| writing after the long read | 88.1 | 131 | 129 |

The 2-card engines run a different file, Unsloth's UD-Q4_K_XL GGUF of the same model, because neither of them can
load IQ3_XXS. So this is not a like-for-like comparison of engines: it shows what one card does next to two.

### Perplexity

512-token chunks, the second half of each chunk scored (llama-perplexity's method, `bench/ppl_compare.sh`):

| text | Project Neo | llama.cpp |
| --- | ---: | ---: |
| llama.cpp ggml-cuda source (`bench/texts/ggml-cuda-12.files`) | 2.2014 | 2.2022 ± 0.031 |
| Vim's `version9.txt` | 3.3893 | 3.3880 ± 0.052 |

## How it was measured

- Speed: upstream Scream-P100's `bench/bench.py` (Megla123/Scream-P100), one slot. Its tests: `fresh` (12 new
  prompts, 300 tokens each, greedy, reasoning low), `edit` (the model repeats a Python file and a Markdown file with
  a small change; drafting pays here), `long` (one cold read of ~38.8K tokens, then up to 200 tokens). The 2K and 8K
  prompt rates come from `bench/ctx_speed.py`.
- Clean A/B on one card: a freshly started server for each run, the builds alternating (A B A B), the mean of two
  runs (`bench/ab.sh`, `bench/abn.sh`, `bench/prompt_ab.sh`). Warm: the n-gram table already in the page cache.
  Project Neo's loop guard off for speed runs.
- Nothing else was running on the machine during Project Neo's runs. The 2K prompt rate is the mean of five cold
  starts (830 to 870 tok/s); a prompt that short varies a few percent from start to start.
- Machine: Core i9-7900X, 92 GB DDR4, P100 at PCIe x16. The 2-card engines were measured one at a time on the same
  machine, the day before.

## Requirements

- A Tesla P100 (sm_60). The kernels target sm_60 only.
- CUDA 12.x. CUDA 13 dropped sm_60.
- A host compiler that CUDA 12.6 accepts (gcc 13 or older), CMake 3.24 or newer.
- An x86-64 CPU with AVX2 (AVX-512 optional).
- About 64 GB of RAM recommended, so the 41 GB n-gram table stays in the page cache. With less, its rows are read from
  the SSD, which works but is slower.
- Python 3 with `jinja2` and `tokenizers` for the server (`numpy` for some bench scripts).
- The model files from
  [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
  - [`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) (15.5 GB),
  - [`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) (41 GB).

  The IQ3_XXS file is split 1 of 2; the BF16 n-gram file is its split 2. Put it next to split 1 under the split-2
  name (a link is enough):

  ```bash
  cd /path/to/models
  ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
  ```

## Build

```bash
CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=g++-13 engine/build.sh     # into engine/build
```

`engine/build.sh` takes `CUDA_HOME` (default `/usr/local/cuda-12.6`), `CUDAHOSTCXX` (default `g++-13`), `CMAKE`, and
optionally `LLAMA_DIR`, a llama.cpp source and build tree for the reference tools (`test_quant`, `ref_llama`). The
engine itself does not link llama.cpp.

## Run

```bash
pip install jinja2 tokenizers
NEO_MODEL=/path/to/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf server/run.sh 65536 0 8094
#                                                                             context  GPU  port
```

`server/run.sh [CTX] [GPU] [PORT] [server args]` uses `NEO_MODEL` (split 1; split 2 must be next to it) and `PYTHON`
(default `python3`). The server answers once the weights are on the card and all its GPU memory is reserved; the n-gram
table is paged into memory by a background thread.

Endpoints (OpenAI-compatible, one request at a time):

- `POST /v1/chat/completions`: messages, streaming or not; the reasoning comes back as `reasoning_content`. Tools are
  passed to the model's chat template.
- `POST /v1/completions` and `POST /completion` (llama.cpp style, with llama.cpp-style `timings`).
- `GET /v1/models`, `GET /health`, `GET /stats` (cumulative decode steps, drafted, accepted and emitted tokens; the
  context size, the batch, and the free VRAM now and when the server became ready).

Request fields: `max_tokens` (or `max_completion_tokens`, `n_predict`), `temperature`, `top_p`, `top_k`, `min_p`,
`seed`, `stop`, `stream`, and:

- `reasoning_effort`: `off`, `low`, `high` or `xhigh` (also `none`, `minimal`, `medium`, `max` as aliases), or
  `chat_template_kwargs: {"enable_thinking": false}`. The server default is set with `--reasoning-effort` (`run.sh`
  uses `xhigh`).
- `loop_guard`: see [Loop guard](#loop-guard).

Sampling defaults come from the GGUF's `general.sampling.*` keys when present (otherwise temperature 1.0, top-p 1.0,
top-k off).

Environment switches that matter:

| switch | default | what |
| --- | --- | --- |
| `SOLO_BATCH` | unset | prompt tokens per forward call, same as `--batch`; unset chooses 2048, 1024 or 512 (see [VRAM and context size](#vram-and-context-size)) |
| `SOLO_LOOP_GUARD` | `nudge` | server default for the loop guard (`off`, `report`, `nudge`, `end_reasoning`, `stop`) |
| `SOLO_LOOP_ESCALATE` | `8192` | with `nudge`: end the reasoning if a loop goes on this many tokens after detection (0: never) |
| `SOLO_DRAFT_SET` | `engine/data/draft_set_qwen4.txt` | the MTP draft vocabulary: the 64K tokens the model generates most (`bench/draft_corpus.py`, `bench/draft_set.py`); empty means token ids 0..65535 |
| `SOLO_NGRAM_WARM` | `1` | page the n-gram table and token embedding into the page cache in the background at load |
| `SOLO_CALIBRATE` | `1` | measure draft costs at load; `0` uses fixed costs, for repeatable drafting in A/B tests of outputs |
| `SOLO_GEMM_H2` | `1` | half2 prompt GEMM (see [Numerics](#numerics)); `0` restores the fp32 GEMM |
| `SOLO_GEMM_N` | `1` | the k_gemmN family of prompt GEMMs; `0` restores the earlier half2 kernel |
| `SOLO_HALF2` | `1` | half2 for verify windows of 2-16 tokens; `0` restores fp32 |
| `SOLO_ATTN_S`, `SOLO_GDN2` | `1` | sparse prompt attention and the two-kernel prompt GDN; `0` restores the older kernels |
| `SOLO_GN_L`, `SOLO_GN_D64`, `SOLO_GN_D128`, `SOLO_GN_Q128`, `SOLO_GN_KSD`, `SOLO_D2L` | `1` | newer prompt GEMM kernels, tile sizes and weight layouts; `0` turns each off |
| `SOLO_ETINY` | `8` | a separate GEMM for expert tiles of at most this many tokens; `0` turns it off |
| `SOLO_ATTN_CELLS` | `80` | selected cells per block in the decode attention (see [Numerics](#numerics)); `0` splits the work by position, as before |
| `SOLO_IDX_T`, `SOLO_GDN4`, `SOLO_HC_TAIL`, `SOLO_MTP_KV` | `1` | the newer indexer, decode GDN, decode hc chain and MTP catch-up; `0` restores the older ones |

`engine/build/solo_cli` runs the engine without the server (prompt logits, greedy generation, timing, perplexity).

## VRAM and context size

The default is a 64K context (65,536 tokens), with prompts read 2,048 tokens at a time (the batch). All GPU memory is
reserved while the server starts, before it reports ready (`solo: ready: all VRAM reserved, ...` in its log). Nothing
more is allocated after that, so a running server cannot run out of VRAM. On a P100 with nothing else on the card:

| context (`--ctx`) | prompt tokens per call (`--batch`) | VRAM left free |
| --- | --- | --- |
| 65,536 (default) | 2,048 | 289 MiB |
| 65,536 | 1,024 | 621 MiB |
| 98,304 | 1,024 | 203 MiB |

- The batch is chosen at startup: 2,048 if it fits, else 1,024, else 512, with a line in the log saying why. Prompts
  read about 5% slower at 1,024 and about 20% slower at 512; writing speed is about the same.
- `--ctx 98304` (or `server/run.sh 98304 0 8094`) gives a 96K context. It runs at batch 1,024, because 2,048 does not
  fit. Tested with prompts of 94K tokens: a code hidden at four depths was found 4 out of 4 times, and the prompts were
  read at 826-841 tok/s (`bench/needle_long.py`).
- `--batch N` or `SOLO_BATCH=N` is taken as given. If it does not fit, the server stops with a message that names a
  batch or a context that would.
- At the context limit: a prompt that is too long gets HTTP 400 (`context_length_exceeded`), also for streamed requests.
  An answer that reaches the end of the context stops with `finish_reason: "length"`. The last 20 positions are kept
  free for draft windows.

## Numerics

- Weights are used exactly as stored; dequantization matches llama.cpp bit for bit for all 13 types in the file.
- K/V cache: int8 (q8_0 blocks, Hadamard-rotated like llama.cpp).
- Single-token decode, decode experts, attention and the GDN state: fp32 activations and fp32 accumulation.
- Prompt reading (windows of 17+ tokens), quantized matrices including experts: half2 by default, chosen after quality
  gates; `SOLO_GEMM_H2=0` restores the fp32 GEMM. BF16/F32 matrices stay fp32. What is fp16:
  - the weights as d*q - m with q an exact fp16 integer (|q| <= 128; every value of every matrix is checked at load);
  - the activations, scaled per (row, 256-value block) by a power of two into [8, 16);
  - partial sums of products, flushed to fp32 (the bound keeps every partial below 32768).

  Scales, K-quant mins (fp32 activation sums), the per-256 rescale, split-K and the outputs stay fp32. The basic
  kernel, k_gemmN, groups the fp16 partials by k pairs: a half2 accumulator holds one output, its low half the even k,
  its high half the odd k, each half at most 16 products (flushed every 32 k; every 16 k for Q6_K, IQ2_XS, IQ2_S,
  IQ1_M), then acc += (d 2^-s) (lo + hi) in fp32. The newer kernels below keep these partial sums.

  k_gemmN's gates against the fp32 GEMM: perplexity (batch 512) 2.2013 / 3.3868 (fp32 2.2002 / 3.3872; ggml-cuda-12 / vim9);
  logits KL / top-1 agreement 9.3e-3 / 96.5% on a 113-token prompt and 1.7e-3 / 99.2% at ~8K tokens; needle
  retrieval 3/3 at 43.8K tokens; long answers read for coherence; self-correction
  markers ("wait", "hmm", "actually"...) 3.37 per 1K tokens against fp32's 4.53 and llama.cpp's 5.28 on the same 36
  prompts (`bench/hesitation.py`).
- Newer prompt GEMMs, first step. Bit-identical prompt logits: k_gemmL, which loads each weight slice once
  (`SOLO_GN_L=0` goes back to k_gemmN), 64-token dense tiles (`SOLO_GN_D64=0`), and the lane-sliced IQ2 / IQ3_XXS experts
  (D2L, `SOLO_D2L=0`; every value checked bit for bit at load). Expert tiles of at most 8 tokens run in k_gemmS
  (`SOLO_ETINY=0` turns it off): the same fp16 partial sums as k_gemmN, the fp32 additions in another order. D2L's decode
  kernels are fp32 regroupings too. Perplexity before -> after: 512-token chunks 2.2005 / 3.3865 -> 2.2022 / 3.3864, window
  path (batch 8) 2.2012 / 3.3837 -> 2.2009 / 3.3856, 8192-token chunks 1.6908 / 2.7937 -> 1.6898 / 2.7928; needle 3/3 at 43.8K.
- Newer prompt GEMMs, second step (128-token dense tiles, MTP catch-up, batch 2048). The fp16 quantities, the 16-product
  partial sums and their grouping are unchanged.
  - Bit-identical: the tiles themselves (`SOLO_GN_D128=0` turns them off) and the MTP catch-up that stores only K/V rows
    and index keys (`SOLO_MTP_KV=0` runs the whole block).
  - fp32 additions in another order: matrices whose K is split over more blocks (`SOLO_GN_KSD=0`, Q8_0 tiles
    `SOLO_GN_Q128=0`) and the prompt's indexer scores (`SOLO_IDX_T=0`).
  - The MTP input projection, used only to draft, now takes the half2 GEMM for long prompts as well.
  - Prompts are read 2,048 tokens at a time (`SOLO_BATCH=1024` for the earlier size).

  Perplexity before -> after: 512-token chunks 2.2022 / 3.3864 -> 2.2014 / 3.3893, window path 2.2009 / 3.3856 unchanged,
  8192-token chunks 1.6898 / 2.7928 -> 1.6921 / 2.7941. Logits KL / top-1 agreement 0 / 100% at 113 tokens, 2.2e-3 / 100% at
  ~8K. Needle 3/3 at 43.8K.
- Decode attention in long contexts (`SOLO_ATTN_CELLS=0` restores the older split): a decode step reads about 2,050
  selected cells per layer, and its work is split by those cells instead of by position, which left most of the card
  idle in long contexts. fp32 throughout, the sums grouped differently; prompt reading and the first ~2K tokens are
  bit-identical. A one-token step at 39K / 78K / 94K tokens takes 12.6 / 13.3 / 13.5 ms instead of 15.1 / 18.6 / 19.8.
  Perplexity over 8192-token chunks on the window path, before -> after: 1.6904 / 2.7944 -> 1.6901 / 2.7948 (4-token
  windows), 1.6901 / 2.7921 -> 1.6916 / 2.7944 (16-token windows). Logits KL / top-1 agreement at 8K tokens: 1.1e-3 /
  100% (one token), 2.5e-3 / 99.2% (4), 1.4e-3 / 99.6% (16). Needle 3/3 at 43.8K and 4/4 at 94K.
- Drafted tokens are accepted only when they match the model's own choice, but draft windows add up their floating-point
  sums in a different order from single-token decoding, partly in half precision, so greedy text can occasionally differ
  from a run without drafting. Draft lengths also depend on costs timed at load, so two server starts can differ too;
  `SOLO_CALIBRATE=0` fixes the costs.
- Decode hc chain (`SOLO_HC_TAIL=0` goes back to three launches): for windows of up to 8 tokens the hc post-norm, the
  down_inject matvec and the up-mix run as one persistent kernel. fp32 throughout; bit-identical at one token; for 2-8
  tokens the down_inject sums use the one-token grouping per column (an fp32 regrouping). Window-path perplexity (batch 8)
  2.2003 / 3.3830 before, 2.2012 / 3.3837 after; prompt logits and greedy tokens identical.
- Decode and verify-window GDN (`SOLO_GDN4=0` restores the older kernel): 4 threads per state column; the delta-rule sums
  over the 128 state rows are 4 partial sums of 32 added in order (an fp32 regrouping of the same products). Perplexity
  (batch 16, the window path) 2.2009 / 3.3852 before, 2.2021 / 3.3839 after; 200 greedy tokens identical after the 113-token
  prompt, 195 of 200 after the 8K prompt; needle 3/3 at 43.8K.
- Prompt attention (sparse, `SOLO_ATTN_S`) and prompt GDN (`SOLO_GDN2`) are fp32 regroupings of the same products
  (outputs within 2-6e-7 relative rms of the older kernels). Perplexity over 8192-token chunks: 1.6923 / 2.6819 before,
  1.6923 / 2.6802 after. Needle 3/3 at 43.8K.
- Verify windows of 2-16 tokens, dense matrices (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS): half2 by default, chosen after
  quality gates; `SOLO_HALF2=0` restores fp32. What is fp16:
  - the activations, scaled per (column, 256-value block) by a power of two so the block's largest |x| is in [32, 64);
  - per lane, two fp16 partial sums of 4 products each for every 8-weight group (bounded below 32768).

  The weights decode exactly to fp16 integers. Block scales, Q4_K/Q5_K mins (with fp32 activation sums), the sums
  across lanes and the row sums stay fp32. Gates: perplexity 2.1980 / 3.3841 (ggml-cuda-12 / vim9) against fp32
  2.2004 / 3.3823 and llama.cpp 2.2022 ± 0.031 / 3.3880 ± 0.052; logits against fp32 on a 113-token prompt: top-1
  98.2%, KL 1.0e-2 (llama.cpp's own logits are at KL 3.0e-2 from fp32); long answers coherent.

## Sampling

- Temperature > 0: Gumbel-max over the kept tokens, the noise in fp64 from 52 random bits (u in [2^-53, 1 - 2^-53]),
  an exact sample of the softmax (checked against it on real rows: `engine/tests/test_sample`, `bench/samp_check.py`).
- Draft checking samples every window row with the same sampler (sample-and-match): a drafted token is kept only when it
  equals the token sampled for its position. The logits it samples from can differ slightly from single-token decoding's
  (see [Numerics](#numerics)).

## Loop guard

Server and sampler side, on the request's generated tokens only (the prompt never counts).

- Detector (~0.4 us per token): at each generated position, the last 32 tokens also end at an earlier position
  (3-gram index, most recent of 32 candidates, within 4K tokens), and the text is exactly periodic with that distance
  for max(2 x period, 256) tokens, i.e. three or more verbatim copies. Zero detections on 36 normal answers x 3
  setups, long 14-40K-token reasoning, and real repetitive code and markdown tables (~356K tokens).
- `loop_guard` per request: a string, or an object with `mode`, `escalate` and detector fields (`span`, `min_rep`,
  `window`, `mult`, `base`, `allowed`, `decay`). Server default `--loop-guard nudge --loop-escalate 8192` (env
  `SOLO_LOOP_GUARD`, `SOLO_LOOP_ESCALATE`). Modes:
  - `off`: nothing runs, the plain engine (byte-identical);
  - `report`: `loop_detected` and `loop_stats` in the response, output unchanged;
  - `nudge`: after a detection, a DRY-style penalty mult x base^(min(m, 24) - 4) (1.0, 1.75) on the one token that
    would extend the loop while the last m >= 4 tokens follow the period; it lapses 512 tokens after the loop
    breaks. With `escalate` > 0, a loop still going that many tokens after detection, or detected again, ends the
    reasoning block (or stops the answer with `finish_reason: "loop"` outside reasoning);
  - `end_reasoning`: inside reasoning, emit `</think>` at detection and let the model answer; outside, stop;
  - `stop`: end with `finish_reason: "loop"`.
- With drafting: the guard state is computed from the token history at every position, verify rows included, so a draft
  window gets the same penalties as one-token decoding. With no detection the output is byte-identical to `off`
  (36/36 answers, `SOLO_CALIBRATE=0` for repeatable drafting).
- Known limit: text that is asked to repeat verbatim ("write this line 150 times") is flagged after ~22 copies; send
  `"loop_guard": "off"` for such requests. Speed benchmarks run with the guard off.

## Layout

| path | what |
| --- | --- |
| `engine/src/` | the engine: GGUF loader, kernels, forward pass, drafting, sampling, C API (`libsolo_api.so`) |
| `engine/tests/`, `engine/tools/` | kernel tests and microbenchmarks; `solo_cli`; `ref_llama` and `cmp_logits.py` for comparing with llama.cpp |
| `engine/third_party/ggml/` | ggml's `ggml-common.h` (block layouts and grid tables), MIT |
| `engine/data/` | the MTP draft vocabulary |
| `server/` | the OpenAI-compatible server and `run.sh` |
| `bench/` | speed, perplexity and quality scripts (settings in `bench/env.sh`), texts, the draft corpus and raw results |
| `bench/charts/` | the scripts that draw the images in `docs/images/` |

The bench scripts read their paths from the environment (`bench/env.sh`): `NEO_MODEL`, `PYTHON`, `CUDA_HOME`,
`BENCH_PY` (the path to upstream Scream-P100's `bench/bench.py`), `STRATA_DIR` (the Strata v0.2.9 checkout bench.py
reads its texts from), `LLAMA_CPP_BIN` (llama.cpp's `build/bin`, for `bench/llama_ref.sh` and
`bench/ppl_compare.sh`), `NEO_DATA` (token files for the precision gates) and `NEO_OUT` (results).

The images are drawn by `bench/charts/release_charts.py` (`python bench/charts/release_charts.py`). It needs Pillow
and the Windows fonts Georgia and Consolas; set `BENCH_FONTS` to the folder holding them if it is not
`C:\Windows\Fonts`.

## Credits

- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format and the quantization formats Project Neo
  reads, and the reference it is checked against. One header, `ggml-common.h`, is borrowed for the block layouts and
  grid tables (MIT, attributed in `engine/third_party/ggml/` and `THIRD_PARTY.md`).
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): the GSQ-RCO quantization and the IQ3_XXS file.
- [Qwen](https://huggingface.co/Qwen): the Qwen4-35B-A3B model.
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100): `bench.py`, used for every speed number here, and
  the q4e engine in the 2-card comparison.
- The r/P100Users community, for the name.

## Licence

MIT, see `LICENSE`. Third-party material is listed in `THIRD_PARTY.md`.
