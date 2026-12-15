# Changes

## 0.7.0 (2026-12-15)

- **Faster decode:** the verify windows of drafting (2 to 16 tokens) on the lane-sliced matrices (Q4_K, Q5_K, Q6_K,
  IQ4_XS) run in a new kernel, `k_ls_mvs`: the activations are staged in shared memory and all of a window's columns are
  taken in one pass instead of in parts of 8, with the rows per warp chosen by column count and matrix height
  (`SOLO_LS_MVS=0` gives the earlier kernels, with the same results bit for bit). One card, three runs each, 0.6.2 ->
  0.7.0, tokens/s: decode of fresh text (`bench.py`) 101.0 -> 108.9 (+7.9%), after a 16.9K-token prompt 102.6 -> 110.1
  (+7.3%), drafting tasks at the start of the context 110.1 -> 120.3 (+9.3%) and at ~15K tokens 97.5 -> 104.2 (+6.9%).
  Prompt reading is unchanged within noise (4K / 15K / 64K: 886 / 897 / 895 -> 881 / 891 / 892). Several cards
  (`bench/cards.py`, two runs): three conversations on three cards decode at 107.6 tokens/s each and 322.0 summed
  (2.98x) on 300-token answers, against 108.2 on one card; on 2,048-token answers 97.9 each and 293.7 summed, against
  99.3. Long answers gain less (4 to 5.5%) than fresh ones (7 to 8%).
- **16-product fp16 partial sums (H16),** on by default: in `k_ls_mvs` each fp16 partial sum takes two 8-value groups, 16
  products, before the fp32 conversion, instead of 8. A numeric change, taken after quality gates: full-text perplexity on
  Vim's `version9.txt` 3.3797 in 4-token drafting windows with H16, against 3.3832 one token at a time and 3.3825 with 8
  products (ggml-cuda source: 2.1993, 2.2020, 2.2007); needles 3/3; answers at temperature 1 clean. **`SOLO_MVS_H16=0`**
  restores 8, 0.6.2's arithmetic bit for bit. Single-token decode and prompt reading are not affected.
- **Stored conversations: NEO_ARITH 2.** H16 changes the K/V rows and recurrent state that drafted windows leave, so the
  engine's stored-state version went up: conversations stored on the drive by 0.6.2 are read again when they come back,
  not continued. Their files are ignored and are the first to be deleted when space is needed.
- **Log-probabilities:** `logprobs` and `top_logprobs` (up to 20) in chat and `/v1/completions`, OpenAI's formats,
  streamed and not. The engine computes them on the card from the logits it sampled (log-softmax at temperature 1, before
  top-k, top-p and min-p); with drafting, from the verify pass's row that decided the token. Checked against a CPU
  reference in double from the same logits: the largest difference is 2.9e-6 (engine/tests/test_logprobs.cu), also for
  drafted answers replayed window by window. Requests without them run nothing new and write at the same speed (102.98
  against 102.93 tokens/s); with 20 top tokens, about 7% slower.
- **`GET /metrics`** in the Prometheus text format: requests, tokens read and written, speeds, images, parked and stored
  conversations, and each card's VRAM, temperature and power, from the figures the web page already collects. It needs
  the API key when one is set.
- **Anthropic's Messages API:** `POST /v1/messages` (streamed and not, with the documented events and pings),
  `/v1/messages/count_tokens`, and the model list in Anthropic's shape; `x-api-key` as well as `Authorization`. Text,
  images, tools (`tool_use` and `tool_result`, parallel calls, `tool_choice`), thinking (with Neo's reasoning effort),
  stop sequences, and Anthropic's errors. Tested with Anthropic's own Python SDK (server/tests/anthropic_live.py):
  33 checks, among them that the SDK's `get_final_message()` rebuilds the very message the unstreamed call returns. See
  [API](https://github.com/JahadTK/Project-Neo/wiki/API#anthropic-api) in the wiki.
- **Constrained output:** `response_format` `json_object`, `json_schema` (nested objects, arrays, enums, patterns,
  formats, `$ref` and recursion; keywords it cannot enforce are refused by name), `regex` and `grammar`; strict tools
  (`strict: true`), whose call arguments follow their schemas; the Anthropic endpoint's `output_config.format` and strict
  tools. The engine follows the answer through a byte-level pushdown automaton compiled from the grammar
  (engine/src/constrain.cpp) and checks each sampled token; only a refused one is drawn again, on the card, from the same
  random numbers over the allowed tokens (sample.cu, k_sample_masked), so the result is the exact constrained sample, also
  with drafting. Reasoning stays free. Checked: 68 offline checks against the real tokenizer (server/tests/test_constrain.py)
  and 25 live ones (server/tests/test_constrain_live.py), every answer valid against its schema. Cost: about 2 to 9 us a
  token, and a draw again about once an answer (0.2 to 0.7 ms in all per answer).
- The API features change nothing for requests that do not use them: measured on the API work before H16 was merged, 28
  greedy and seeded chat, completion and tool-call answers were byte-identical to 0.6.2's (with `SOLO_CALIBRATE=0` so that
  drafting is the same from one start to the next). With H16 on, drafted windows add up their sums differently, so greedy
  text can occasionally differ from 0.6.2's; `SOLO_MVS_H16=0` gives 0.6.2's arithmetic.
- The README is shorter; the details moved to the [wiki](https://github.com/JahadTK/Project-Neo/wiki), with a new
  [API](https://github.com/JahadTK/Project-Neo/wiki/API) page for the OpenAI and Anthropic APIs, constrained output,
  logprobs and `/metrics`.

## 0.6.2

- **Fixed: image prompts could get wrong positions** through the server. The server handed the engine an image's M-RoPE
  positions in a temporary array, and the engine kept only a pointer to it; by the time it read them, the memory had
  been freed and reused, often by the prompt's own tokens. So the first tokens of an image prompt could get wrong
  positions, depending on what had run before: answers about an image stayed sensible but could differ from the
  correct ones, and from one run to the next. The engine now keeps its own copy. With the fix, every greedy image answer
  over 13 test images (PNG, JPEG and WebP) matches the reference exactly, run after run. 0.6.0 described this as an MTP
  drafting quirk; MTP had nothing to do with it. Text never passes positions and is byte-identical to 0.6.1.

## 0.6.1

- **WebP images,** lossy and lossless, with or without transparency (ignored, as for PNG). The decoder is libwebp 1.6.0's,
  built into the engine (BSD licence, in `THIRD_PARTY.md` and the engine's notice). Animated WebP is refused with a
  clear 400, and the same size limits apply before anything is decoded.
- **Cards added and taken off while the server runs,** from the web page: "Load the model here" on a free P100, "Take
  the model off this card" in a card's pop-up, or the Cards setting on the Advanced tab. A new card loads in about 15 s
  while the others keep writing at full speed (measured: 92 tokens/s on the card already serving, against 91 alone); a
  card taken off first hands its conversations to the others, which continue them without reading them again. The last
  card is never taken off. `gpus` in `neo.conf` follows.
- The server now always runs as the several-card server, also on one card, with the cards numbered as `nvidia-smi`
  numbers them. Fixed with it: a card list such as `1,2` was renumbered to `0,1` inside the server.
- Fixed: a request forcing a tool call (`tool_choice`) with several tools chose the tool on the first card's engine,
  whichever card served the request.
- The web page shows every card in number order, Neo's solid and the others dashed.
- Text answers are byte-identical to 0.6.0's (ISTA and Swift).

## 0.6.0

- **Images.** The model reads PNG and JPEG images in chat messages, OpenAI style (`image_url` parts with base64 data
  URLs), several per message and per conversation. Turn it on in setup or with `./neo config images on`, which downloads
  the image projector (0.9 GB, from the ISTA-DASLab release at the pinned revision, SHA-256 checked); off is the default,
  and then nothing of it loads. The encoder runs on the CPU inside the server and serves every card; an image becomes one
  token per 32x32 pixels, at most 480 (larger ones are scaled down), and encodes in 0.8 s (320x240) to 6.7 s (480
  tokens) on a 10-core CPU with AVX-512, 7.6 s with AVX2. Its output agrees with llama.cpp's (final embeddings cosine
  0.9996 or better; answers as close to llama.cpp's as on text). See [Images](https://github.com/JahadTK/Project-Neo/wiki/Images).
- **An image is encoded once.** A conversation that goes on, comes back after another one, or moves to another card keeps
  its images where they were read; only images in the part of a prompt that is actually read are encoded.
  `timings.images_*` and `timings.image_encode_ms` say what happened.
- **Bad images fail clearly:** WebP, GIF and other formats, cut-off or damaged files, decompression bombs and very long
  strips get a 400 that names the image. An image is never dropped silently. The server fetches http(s) image URLs only
  with `--image-fetch`.
- **Stored conversations with several cards.** `conversations_disk` now works with several cards too: they share one
  place, and a stored conversation continues on whichever card is free.
- **The web page.** The server's own address in a browser shows a page (see [Web page](https://github.com/JahadTK/Project-Neo/wiki/Web-Page)):
  Monitor (speed, cards, processor, memory, drives, power and tokens per watt-hour, the queue, the latest requests with
  their details, and a timeline per card), Advanced (the settings, the server log, and a restart that asks first while
  answers run, and can store the parked conversations so they continue after it) and Hardware (card power limits, clock
  cap and idle clocks, the processor's boost, governor and power limit, and fan curves). It works on a phone. With an API
  key, the page asks for it first.
- **Hardware controls** need a root helper, off by default: `sudo ./neo hardware enable` (`--dry-run` changes nothing;
  `disable` removes it and gives the fans back to the board).
- **New settings** (`./neo config` and the page): `draft_mtp`, `draft_lookup`, `loop_guard`, `loop_escalate`, `batch`,
  `alias`, `stop_grace`, `ngram_warm`, `image_fetch`, `image_max_mb`, `image_cache_mb`, `image_max_tokens`,
  `image_threads`. The model name, the loop guard, `image_fetch` and `image_max_mb` apply without a restart.
- **A server open to the network without an API key** is now allowed, with a warning, instead of refused; setup keeps
  that choice when it is run again.
- **Updating from 0.5.1 needs one line first:** `echo '* -text' >> .git/info/attributes` in the Project-Neo folder, then
  `./neo update`. 0.5.1 stored five files with Windows line endings while its `.gitattributes` asks for Linux ones, so
  0.5.1's updater sees them as changed by hand and stops. 0.6.0 stores them with Linux line endings, and its updater
  ignores differences in line endings alone.
- Fixed: `./neo start` right after a stop could fail with "port already used" while the old server's port was still
  being released; it now waits up to 15 s.
- Text answers are byte-identical to 0.5.1's (ISTA and Swift).
- Known: with MTP drafting on, a repeated image prompt can keep the wording of an earlier drafted answer instead of the
  greedy one; the answers stay correct and only the wording differs (text is not affected). Found while testing, to be
  fixed in a later version; `draft_mtp off` avoids it. *(Fixed in 0.6.2, where the real cause is explained: image
  positions read after they were freed, not MTP.)*

## 0.5.1

- **A correction: the several-card figure.** 0.5.0 said three cards gave 275 tokens/s together. That number was tokens
  over wall time with prompt reading counted in, not what the cards decode. Measured properly (each conversation's decode
  rate, and the tokens generated inside the window where all of them are decoding; prompt reading left out of both), three
  conversations on three cards decode at 101.8 tokens/s each and **304 tokens/s summed** on the fresh test (283 on a
  2,048-token answer), against 100.7 on one card. End to end, prompt reading included, the same test gives 271. The
  README, the images and the wiki now give both kinds of figure, each labelled; `bench/cards.py` measures them.
- **A second model file: Swift.** Setup asks which one, with ISTA's as the default; `--variant ista|swift` for scripts.
  Swift ([ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF),
  Apache 2.0) is UkisAI's fine-tune of the same model, trained to think for fewer tokens; it uses the same engine and the
  same n-gram table. `./neo config variant swift` switches later and downloads only its 15.5 GB of weights; `./neo
  status` and `./neo doctor` say which one is configured. A conversation stored by one file is never continued by the
  other. Measured here: 7% less reasoning on average over 54 prompts and answers 12% sooner, the same answers right,
  slightly lower perplexity, the same speed (see the README).
- Fixed: the server refused to start on any card but the first one when it was given a card by number.
- Fixed: `server/run_unity.sh` had Windows line endings in 0.5.0, which bash rejects.
- The engine is unchanged: 0.5.1 uses 0.5.0's engine file, and greedy answers are byte-identical to 0.5.0's.

## 0.5.0 (Project Neo Unity)

- **Several cards, one port.** `./neo setup --multi-gpu 0,1,2` (or `./neo config gpus 0,1,2`): each card keeps a
  complete copy of the model, so a request runs at full single-card speed and the cards add up. Three cards served three
  conversations at 275 tokens/s together against 92 for the same three on one card (3.0x), with the same latency per
  request. Those are throughput figures (tokens over wall time, prompt reading included); the decode rate a single
  request writes at is 98 tokens/s on one card or three, since a request never spans cards.
- **Conversations move between cards.** A conversation parked on a card that is busy with another one is handed to a free
  card and continues there: 35 ms for 250,000 tokens, and the answer is the same as if it had never moved. Nothing is
  read again.
- **One conversation store for all cards**, so a conversation can be picked up by any of them; the 41 GB n-gram table is
  still shared and counted once.
- `./neo status` shows a line per card, with the requests each served and the conversations it took over or handed on;
  `./neo doctor` says whether the cards in `neo.conf` can be used together.
- One card behaves exactly as 0.4.0 did: the same speed (fresh decode within 0.03% of 0.4.0 over four alternating runs)
  and the same answers.

## 0.4.0

- A context of up to 768K tokens on one card (`./neo config context 768K`): older parts of the conversation stay in the
  computer's memory. Short prompts are as fast as before.
- Several conversations: each is set aside in memory, and on the drive if you allow it, and continued without reading it
  again.
- New settings: `conversations_ram`, `conversations_disk`, `conversations_folder`.

## 0.3.0

- `./neo`: one command for setup, start, stop, restart, status, test, update and more. `./neo setup` downloads a ready-made
  engine (no compiler, no CUDA toolkit), the Python packages and the model, or uses the copies that are already there.
- Tool calls: the model's calls come back as OpenAI `tool_calls`, streamed or not, with `tool_choice`. Agents work.
- Text stays text: control tokens such as `<|im_end|>` inside messages, files or tool results can no longer end a message or
  pose as another one. Only `/v1/completions`, which takes raw prompts, still reads them as control tokens.
- Long conversations: a new message continues from what was already read. Before, a reasoning chat whose client leaves out the
  earlier reasoning was read again from the start on every turn.
- Less memory is enough: the 41 GB n-gram table can be read from an SSD instead of being kept in memory, at nearly the same
  speed (`ngram = auto`, `ram` or `drive`). 8 GB of memory is enough; before, 64 GB were recommended.
- Long reads: streams answer at once and send a sign of life while a long prompt is read, and progress data on request.
- A client that disconnects frees its place, also in the queue and during a long read.
- Optional API key; needed to open the server to the network. `--host 0.0.0.0` without a key is refused now.
- Errors in the OpenAI format.
- `server/run.sh` and the other scripts can be run as the README says (they lacked the permission).

## 0.2.0

- Faster prompt reading and writing, all VRAM reserved at startup, a 96K context option.

## 0.1.0

- First public release.
