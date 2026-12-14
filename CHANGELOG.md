# Changes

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
