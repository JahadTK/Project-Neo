# Changes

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
  0.9996 or better; answers as close to llama.cpp's as on text). See [Images](README.md#images).
- **An image is encoded once.** A conversation that goes on, comes back after another one, or moves to another card keeps
  its images where they were read; only images in the part of a prompt that is actually read are encoded.
  `timings.images_*` and `timings.image_encode_ms` say what happened.
- **Bad images fail clearly:** WebP, GIF and other formats, cut-off or damaged files, decompression bombs and very long
  strips get a 400 that names the image. An image is never dropped silently. The server fetches http(s) image URLs only
  with `--image-fetch`.
- **Stored conversations with several cards.** `conversations_disk` now works with several cards too: they share one
  place, and a stored conversation continues on whichever card is free.
- **The web page.** The server's own address in a browser shows a page (see [The web page](README.md#the-web-page)):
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
