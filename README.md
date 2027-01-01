# Project Neo

![Project Neo](docs/images/neo-unity-cover.png)

Project Neo is a CUDA inference engine for one model, Qwen4-35B-A3B, on one or more Tesla P100 cards (16 or 12 GB). It was
written from scratch for sm_60 and for this model's GGUF; it does not link ggml or llama.cpp (one ggml header is
borrowed for the quantized block layouts). The model sits in VRAM, on one card or split over two that work as one; where it is larger than
the card, the experts used last stay there and the others come from system memory as they are needed. A Python server in front of it speaks
the OpenAI and Anthropic APIs, with tool calls for agents.

Four builds of the model run on it, each on the cards you choose, side by side at one address:

| | size | |
| --- | ---: | --- |
| `ista`, the default | 15.5 GB | ISTA-DASLab's GSQ-RCO **IQ3_XXS** ([file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)): 3.25 bits per weight on average, a per-tensor mix of 13 GGUF types; ISTA reports 100.2% of the BF16 model's task average |
| `swift` | 15.5 GB | UkisAI's fine-tune that thinks for fewer tokens, the same mix ([file](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF), [compared](https://github.com/JahadTK/Project-Neo/wiki/Performance#swift-against-ista)) |
| `iq2s` | 13.4 GB | ISTA-DASLab's IQ2_S: smaller on the card, less accurate |
| `q4` | 24.7 GB | Unsloth's UD-Q4_K_XL ([file](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)): the most accurate, for two cards |

All are Apache 2.0. The model's 20B-parameter n-gram table (41 GB, BF16, used exactly as released; `q4` has its own of 11.5 GB) and the token embedding stay
in system memory or on the SSD and never take VRAM. Another GGUF, or another card, does not work.

The [wiki](https://github.com/JahadTK/Project-Neo/wiki) has the long-form documentation; this page is the short version.

## What it can do

**Any model on any card, or on two that work as one.** `./neo load ista 0` and `./neo load q4 1+2` run side by side, or the other way round, or three models on three
cards. Two linked cards each hold half of a model and both work on every token. Apps choose by the model's name; `/v1/models` lists each with its own context, abilities and
reasoning levels. The web page has a picker for the model, its cards and its context, and draws linked cards linked. If you like, a request loads the model it
names, and a model that nobody uses leaves its cards after a time you choose.
[Models](https://github.com/JahadTK/Project-Neo/wiki/Models)

**Copies on several cards.** `./neo load ista 0,1,2`: each card keeps a complete copy of the model, so a request runs at full single-card speed
and the cards add up: three conversations at once decode at 129.5 tokens/s each on three cards, 386 tokens/s summed,
against 129.5 on one (greedy 300-token answers, prompt reading left out of both). There is no limit in the server; use as many
cards as the computer has. A conversation parked on a card that is busy is handed to a free card in milliseconds and
continues there with the same answer and nothing read again. Copies can be added and
taken off while the server runs.
[Several cards](https://github.com/JahadTK/Project-Neo/wiki/Several-Cards)

**Several conversations at once on one card.** Off by default; `./neo config slots 2` (up to 4) lets a card serve several
conversations side by side instead of one after the other. They share its speed, and a long prompt that comes in does not stop
the answers being written: the card moves between the two many times a second, and a setting says who goes first. An answer is the
same, to the last bit, whatever runs next to it. Of two that write together, one gets about 70% and the other about 50% of its
speed alone, so together the card gets through about 20% more work (30% with four; only about 10% with `q4` on two cards, where a single answer is much faster). It suits several people on one card; coding
agents gain little. Each can have a context of up to 1M tokens with two at once, 991K with three and 669K with four.
[Several conversations](https://github.com/JahadTK/Project-Neo/wiki/Several-Conversations)

**Long conversations, and several of them.** The context can be 64K, 128K, 256K, 512K, 768K or 1M tokens (the model's own
limit), or any size in between; older parts of the conversation stay in system memory. A conversation that is set aside for another one is continued later without reading
it again (105K tokens: about half a second instead of about 100 seconds), and can be stored on the drive to survive a restart.
[Long conversations](https://github.com/JahadTK/Project-Neo/wiki/Long-Conversations)

**Memory.** 8 GB of system memory is enough, for one card or several: the 41 GB n-gram table is kept in memory if it fits
(about 46 GB free) and is otherwise read from an SSD, at nearly the same speed and with the same answers. A card that cannot hold its whole
model needs more: 12.6 GB for the 12 GB P100, 23 GB for `q4` on a single 16 GB card.
[Memory and the n-gram table](https://github.com/JahadTK/Project-Neo/wiki/Memory-and-the-n-gram-table)

**Images.** PNG, JPEG and WebP images in chat messages, off by default (`./neo config images on`). The card that
reads the prompt encodes them, about 0.6 seconds for a photo, in the memory it uses for prompts, so it costs no VRAM; an image is
encoded once per conversation.
[Images](https://github.com/JahadTK/Project-Neo/wiki/Images)

**A web page.** The server's own address in a browser shows live speed, cards, memory, drives and power, the recent
requests and a timeline, and the settings, loads models and takes them off, and updates Neo; with a small helper you install, also power limits, clocks and fan curves.
[Web page](https://github.com/JahadTK/Project-Neo/wiki/Web-Page)

**APIs.** OpenAI's chat completions, completions and Responses API (which Codex CLI uses) at `http://127.0.0.1:8094/v1`, and
Anthropic's Messages API (which Claude Code uses) at the same address (`base_url` without `/v1`), streamed and not.
[Setting up Claude Code, Codex CLI and the SDKs](https://github.com/JahadTK/Project-Neo/wiki/Setting-Up-Tools). Among them:

- **constrained output:** `response_format` with `json_object`, `json_schema`, `regex` or `grammar`, and strict tools
  whose arguments follow their schema. For JSON the schema is also shown to the model in one line at the end of the
  system message; `"instruct": false` in `response_format` leaves it out;
- **log-probabilities:** `logprobs` and `top_logprobs` (0 to 20), computed on the card from the row that chose the token;
- **a limit for the reasoning:** `thinking_budget` in chat completions, `budget_tokens` in the Messages API;
- **penalties and `logit_bias`:** `presence_penalty`, `frequency_penalty`, `repetition_penalty`; a setting Neo does not support is refused, not ignored;
- **`GET /metrics`:** the web page's figures in the Prometheus text format;
- **`GET /v1/models`** lists every model on the computer, whether it is loaded and what it can do (context, reasoning levels, tools, images), for programs that ask.

[API](https://github.com/JahadTK/Project-Neo/wiki/API)

**Agents and tools.** Tool calls work as with OpenAI (`tools` in, `tool_calls` out, streamed or not, several in one answer)
and as with Anthropic (`tool_use` and `tool_result`). Reasoning comes back as `reasoning_content` or a `thinking` block;
on the Messages API the model reasons only if the request has a `thinking` field.
An agent that makes the same tool calls again and again gets a note that it gives nothing new. Control tokens inside a message, a file or a tool result are read as ordinary text, so they cannot end a message or pose
as another one. While a long prompt is read, a stream sends a sign of life every 10 seconds so clients do not time out.
[API](https://github.com/JahadTK/Project-Neo/wiki/API), [Loop guard](https://github.com/JahadTK/Project-Neo/wiki/Loop-Guard)

## Getting started

You need a Linux computer with a Tesla P100 and about 58 GB of free space, on an SSD if possible.

```bash
git clone https://github.com/JahadTK/Project-Neo.git
cd Project-Neo
./neo setup
```

Setup asks a few questions (which cards, which model file, where the models are or should go, the context size, port,
this computer only or the whole network, image input) and does the rest: it downloads the ready-made engine (50 MB), the
server's Python packages and the model (56.5 GB, or whatever part of it you do not have yet), checks everything, starts
the server and tests it. No compiler and no CUDA toolkit are needed. It never uses `sudo` and installs nothing outside
this folder, except the models if you choose another place for them. If it is interrupted, run it again and it continues.

Then:

```bash
./neo chat                       # a small chat in the terminal
```

or point any OpenAI-compatible program at `http://127.0.0.1:8094/v1`, or an Anthropic SDK at `http://127.0.0.1:8094`.

Every question has an option for scripts (`./neo setup --yes --multi-gpu 0,1,2 --models /data/models --context 64K`;
`./neo setup --help` lists them), and `./neo setup --build` builds the engine from source with a pinned toolchain instead
of downloading it. Every push runs the tests that need no card on GitHub (`.github/workflows/tests.yml`);
`.github/ci/run.sh` runs the same steps by hand. [Installation](https://github.com/JahadTK/Project-Neo/wiki/Installation),
[Building from source](https://github.com/JahadTK/Project-Neo/wiki/Building-From-Source)

If something does not work, run `./neo doctor`. It checks the computer without changing anything and says what to do. For a
GitHub issue, `./neo report` puts that check, the settings and the log into one text file, without names, paths, addresses,
keys or anything of your conversations. It sends nothing; read the file, then attach it.
[Troubleshooting](https://github.com/JahadTK/Project-Neo/wiki/Troubleshooting)

| | |
| --- | --- |
| card | one or more Tesla P100, each with nothing else on it: Project Neo uses nearly all of a card's memory. The 16 GB card holds the whole model; the 12 GB card holds about 70% of its experts and gets the others from system memory as they are needed ([below](#the-12-gb-p100)). Other cards do not work. |
| system | 64-bit Linux with glibc (Ubuntu, Debian, Fedora, Rocky and others) and Python 3.9 or newer. Windows, WSL, macOS and Alpine are not supported. |
| driver | NVIDIA driver 525 to 580, with the proprietary kernel module. 580 is the last branch that supports the P100; newer ones do not, and neither do the packages ending in `-open`. |
| memory | 8 GB at least, the same for one card or three. With a 12 GB card 12.6 GB more, which stay reserved. About 46 GB free (59 with a 12 GB card) keeps the n-gram table in memory, which is fastest; the small table needs 19 GB less. |
| drive | an SSD. A hard disk is not suitable, unless the n-gram table fits into memory. |
| processor | any 64-bit Intel or AMD processor; nothing needs AVX2 (since 0.11.1 images are encoded on the card). |

A P100 that the computer does not show at all usually needs "Above 4G Decoding" turned on in the BIOS, and its power
cable, which is the processor (EPS) type.

### The 12 GB P100

It cannot hold the whole model, so Project Neo keeps the experts that were used last on the card, about 180 of each layer's 256, and
the card fetches the others from system memory when a token needs them. The answers are the same, to the last bit. These speeds were
measured with 1.0.0 on a 16 GB card held to the size of the 12 GB one. The real card's own memory is also a quarter slower, which we could not
simulate: expect up to a quarter less than the table, most of all in writing.

| Tokens per second | 16 GB card | held to 12 GB | the same, link as slow as PCIe 3.0 x8 |
| --- | ---: | ---: | ---: |
| writing, one conversation | 116 | 109 | 105 |
| writing, another topic with every answer | 117 | 104 | 96 |
| writing, two conversations at once | 131 | 115 | - |
| writing, four conversations at once | 136 | 115 | 105 |
| reading 16K tokens | 1,086 | 1,088 | 1,091 |
| reading 48K tokens | 1,082 | 1,082 | 1,083 |
| writing after 48K tokens | 94 | 83 | 78 |

The PCIe link counts, the computer's memory hardly: with only 17 GB/s of memory bandwidth left, as with dual-channel DDR3, writing was as fast as
with 55 GB/s. There is nothing to set; `./neo status` says how many experts are on the card.

## Everyday use

| command | |
| --- | --- |
| `./neo start` | starts the server in the background and returns when it answers |
| `./neo stop` | stops it; an answer in progress gets a few seconds to finish |
| `./neo restart` | both; it checks first that the settings can start |
| `./neo status` | is it running, at which address, with which models; one line per card |
| `./neo test` | a quick test of the running server, with a tool call |
| `./neo bench` | a speed test of about four minutes that is the same for everybody, with a small table to share |
| `./neo report` | one text file for a bug report; nothing personal in it, nothing is sent |
| `./neo logs` | the server's log (`-f` follows it) |
| `./neo config` | shows the settings; `./neo config context 768K` changes one; `./neo restart` applies it |
| `./neo config slots 2` | up to that many conversations at once on each card (1 to 4; 1 is the default) |
| `./neo config index_bits auto` | how precisely each conversation's index is kept on the card: `32`, `16` or `8` bits, or `auto` (the default): `16`, or `8` where the context and the slots need it. Fewer bits allow longer contexts with several slots |
| `./neo config idle_unload 30` | takes a model off its cards after 30 minutes without requests to it, so that other programs can use them; 0 (the default): never |
| `./neo forget` | deletes the stored conversations, in memory and on the drive, after asking; those in use stay. `./neo config conversations_days 30` deletes those unused for 30 days by itself. The web page has a list to choose from |
| `./neo config load_on_request last` | a request loads the model it names and waits for it, on the cards that model had last (`first`: the first free P100s); `off` is the default. After `./neo unload` requests wait for `./neo load`, unless `./neo config after_unload load` |
| `./neo config images on` | image input: finds or downloads the 0.9 GB image projector, after asking; `off` turns it off again |
| `./neo models` | the models Neo knows (`ista`, `swift`, `iq2s`, `q4`), which are here, loaded, and where |
| `./neo get swift` | downloads another one, only what is not here yet, after asking. `iq2s` is 2.1 GB smaller on the card and a little less accurate; `q4` is larger, for two 16 GB cards that work as one |
| `./neo load ista 0` | loads a model on a card, beside the others: `0,1` puts a copy on each, `0+1` lets two cards work as one. Without cards, free ones that fit. `--switch` unloads what is in the way |
| `./neo unload q4` | takes one model off its cards; `./neo unload ista 1` only its copy on card 1; without a name, all |
| `./neo config q4.context 256K` | a setting of one model (also `slots`, `index_bits`, `cards`, `alias`); without it the general one counts |
| `./neo config ngram_table small` | the n-gram table rounded to 8 bits: 21.8 GB instead of 41, for computers whose memory holds only that one |
| `./neo setup` | asks the questions again, for example to change the card or the models folder |
| `./neo service on` | starts the server automatically (a systemd user service; off by default) |
| `./neo config load_at_start off` | the server starts with no model and leaves the cards free, until `./neo load` or the web page loads one |
| `http://127.0.0.1:8094/` | the web page: the server's own address in a browser |
| `sudo ./neo hardware enable` | the web page's Hardware tab: power limits, clocks and fans (`disable`, `status`; off by default) |
| `./neo uninstall` | removes what setup made; the models only if you say so separately |

The settings are in `neo.conf`, a small text file; every one is listed in
[Configuration](https://github.com/JahadTK/Project-Neo/wiki/Configuration). After a restart of the computer, run
`./neo start` again, or turn the service on. [Everyday use](https://github.com/JahadTK/Project-Neo/wiki/Everyday-Use)

## Updating

```bash
./neo update
```

shows what is new and asks. The new version is downloaded, checked and tested on your card before anything is replaced; if
it fails, the installed version stays and is started again. Models and settings are kept. `./neo update --rollback` goes
back to the version before. Project Neo never looks for updates by itself; "Check for updates" on the web page's Advanced tab
asks GitHub when you click it, shows the release notes, and can install the newer version ("Update") or go back to the one before.

- **To 1.3.0:** nothing to do. Stored conversations are read again once.
- **To 1.2.1:** nothing to do. Conversations stored by 1.2.0 are continued.
- **To 1.2.0:** nothing to do. Stored conversations of models on one card, and of two linked cards that serve one at a time, are read again once.
- **To 1.1.0:** nothing to do. Conversations stored by 1.0.0 are continued.
- **To 1.0.0:** settings are carried over; the model you had keeps its cards, and its `alias` if you had set one. Without one, apps now see the model under a name of its
  own, such as `qwen4-35b-a3b-iq3_xxs`; the old name still reaches the model that was loaded first. Stored conversations are read again once.
- **To 0.11.1:** nothing to do. Images are now encoded on the card; `./neo config image_encoder processor` keeps them on the processor.
  Stored conversations are continued.
- **To 0.11.0:** nothing to do. Conversations stored by 0.10.0 to 0.10.2 are continued.
- **To 0.10.2:** nothing to do. Conversations stored by 0.10.0 and 0.10.1 are continued.
- **To 0.10.1:** nothing to do. Conversations stored by 0.10.0 are continued.
- **To 0.10.0:** conversations stored by 0.9.0 are continued. Rename any switch you set by hand under an old `SOLO_*` name to
  `NEO_*`; the old names are no longer read. A program that uses the Messages API and wants the model to reason must now ask for
  it (`"thinking": {"type": "adaptive"}`).
- **To 0.9.0:** nothing to do. Conversations stored on the drive by 0.8.0 are continued; 0.9.0 also fixes a fault that could
  make a restored conversation go on slightly differently after a restart, and a 1M context starts again (0.8.0 stopped with
  "not enough VRAM").
- **To 0.8.0:** conversations stored on the drive by 0.7.0 are read again when they come back, not continued: 0.8.0's
  drafting windows of 9 to 16 tokens change their stored state. From 0.8.0 on the engine checks its own arithmetic at
  load, so this is decided by measurement, not by a number.
- **To 0.7.0:** conversations stored on the drive by 0.6.2 are not continued, because 0.7.0's arithmetic changes their
  stored state; when one comes back it is read again. The old files are ignored and are the first to go when space is
  needed.
- **From 0.5.1,** run `echo '* -text' >> .git/info/attributes` once first, in your Project-Neo folder: 0.5.1's updater
  otherwise finds five files "changed by hand" and stops.
- **From a version without `./neo`** (before 0.3.0): see
  [Installation](https://github.com/JahadTK/Project-Neo/wiki/Installation#updating).

## Results

Tesla P100-PCIE-16GB cards at stock clocks (1328 MHz, 175 W limit), tokens per second, greedy, 64K context, nothing else running; version 1.3.0, 31 December 2026. Rows marked ² are from 1.2.0, those marked ¹ from 1.0.0; they were not measured again.

![Every model on one card and on two that work as one](docs/images/neo-models.png)

| one conversation | fresh text | code / doc edits | reading 39K tokens | writing after it |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_XL, two cards | 286.2 | 493 / 498 | 2,449 | 215.5 |
| IQ3_XXS, two cards | 201.9 | 387 / 402 | 2,389 | 171.7 |
| IQ2_S, two cards | 196.1 | 375 / 390 | 2,446 | 164.3 |
| IQ3_XXS, one card | 136.2 | 268 / 277 | 1,132 | 103.5 |
| IQ2_S, one card | 134.2 | 259 / 268 | 1,134 | 115.3 |
| Q4_K_XL, one card | 77.6 | 122 / 128 | 579 | 63.7 |

Swift is as fast as IQ3_XXS. What 1.3.0 changed: [CHANGELOG](CHANGELOG.md).

**With long conversations**, reading the next part / writing the answer, one conversation in a 1M context:

| tokens in the conversation | 32K | 128K | 256K | 512K | 900K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_XL, two cards | 2,462 / 225 | 2,213 / 192 | 1,841 / 186 | 1,474 / 158 | 1,113 / 124 |
| IQ3_XXS, two cards ² | 2,272 / 161 | 2,182 / 148 | 2,004 / 137 | 1,787 / 122 | 1,495 / 103 |
| IQ2_S, two cards ¹ | 2,215 / 146 | 2,133 / 127 | 1,944 / 123 | 1,730 / 102 | 1,472 / 81 |
| IQ3_XXS, one card ² | 1,149 / 124 | 1,101 / 109 | 1,004 / 104 | 873 / 92 | 715 / 80 |
| IQ2_S, one card ¹ | 1,111 / 107 | 1,071 / 94 | 993 / 90 | 872 / 79 | 720 / 67 |
| Q4_K_XL, one card ¹ | 566 / 64 | 558 / 60 | 534 / 60 | 495 / 56 | 441 / 49 |

**Several conversations at once**, all together, with short prompts / at 12K to 19K tokens of context; two of the four texts are code and two prose:

| conversations writing at once | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_XL, two cards | 332 / 277 | 303 / 254 | 313 / 266 | 300 / 255 |
| IQ3_XXS, two cards | 219 / 192 | 233 / 198 | 260 / 228 | 255 / 222 |
| IQ2_S, two cards ¹ | 182 / 169 | 200 / 181 | 231 / 206 | 234 / 208 |
| IQ3_XXS, one card | 163 / 158 | 175 / 162 | 189 / 173 | 189 / 170 |
| IQ2_S, one card ¹ | 141 / 125 | 148 / 133 | 160 / 142 | 159 / 141 |
| Q4_K_XL, one card ¹ | 81 / 76 | 77 / 73 | 79 / 75 | 77 / 75 |

**Reading while another conversation writes**, with two at once and the default `balance`: 1,440 read and 121 written with Q4_K_XL on two cards, 718 and 58 with IQ3_XXS on one (1.2.0).

**Copies on several cards** (1.2.0), one conversation or one prompt per card at once (`bench/cards.py`): the rate of each / the sum of the
rates. Writing and reading are measured apart: neither is in the other's figures.

|  | 1 card | 2 cards | 3 cards |
| --- | ---: | ---: | ---: |
| writing, fresh text, 300 tokens, greedy | 129.5 / 129.3 | 129.7 / 258.5 | 129.5 / 385.9 (2.98x) |
| reading a fresh 60K-token prompt | 1125 / 1125 | 1137 / 2274 | 1133 / 3399 (3.02x) |

![Writing and prompt reading on one, two and three cards: the rate of each conversation or prompt, and the sum](docs/images/neo-unity-scaling.png)

Drafted tokens are accepted only when they match the model's own choice, but draft windows add up their floating-point
sums in a different order from single-token decoding, partly in half precision, so greedy text often differs in places
from a run without drafting, where two tokens are nearly tied
([Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics#drafting-and-exactness)).

The comparison with llama.cpp and with two other engines on two cards, perplexity, Swift against ISTA, and how each figure was measured:
[Performance](https://github.com/JahadTK/Project-Neo/wiki/Performance). What precision is used where, and the gates
behind it: [Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics).

## If you change Neo's code

> **This is not the benchmark, and you do not need it to use Neo.** `./neo test` checks an installation in seconds; `./neo bench` measures its speed in about four minutes.

`tests/full_test.py` is the full test, for people who change Neo or port it to another card. It takes two cards completely for **hours** and checks every part: whether the numbers are still
right, storing and restoring conversations, several at once, the APIs, tools, images and long stress runs. It says loudly what failed and writes a report that can be compared with one from a P100.
A change or a port that is to become part of Neo has to pass it. How to run it: [Contributing](https://github.com/JahadTK/Project-Neo/wiki/Contributing#the-full-test).

## Credits

- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format and the quantization formats Project Neo
  reads, and the reference it is checked against. One header, `ggml-common.h`, is borrowed for the block layouts and
  grid tables (MIT, attributed in `engine/third_party/ggml/` and `THIRD_PARTY.md`).
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): the GSQ-RCO quantization, the IQ3_XXS and IQ2_S files and the image projector.
- [Unsloth](https://huggingface.co/unsloth): the UD-Q4_K_XL file.
- [UkisAI](https://huggingface.co/ukisai): Swift Qwen4-35B-A3B and its GSQ-RCO IQ3_XXS file.
- [Qwen](https://huggingface.co/Qwen): the Qwen4-35B-A3B model.
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100): `bench.py`, used for the speeds of one conversation above, and
  one of the two engines in the 2-card comparison.
- The r/P100Users community, for the name.

More, with every borrowed file and its licence: [Credits and licences](https://github.com/JahadTK/Project-Neo/wiki/Credits-And-Licences).

## Licence

MIT, see `LICENSE`. The ready-made engine contains NVIDIA's CUDA runtime, which stays under NVIDIA's terms (`release/NOTICE.txt`). Third-party material is listed in `THIRD_PARTY.md`.
