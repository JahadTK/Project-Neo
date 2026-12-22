# Project Neo

![Project Neo](docs/images/neo-unity-cover.png)

Project Neo is a CUDA inference engine for one model: Qwen4-35B-A3B on one or more Tesla P100 16 GB cards. It was
written from scratch for sm_60 and for this model's GGUF; it does not link ggml or llama.cpp (one ggml header is
borrowed for the quantized block layouts). Every weight the GPU multiplies sits in VRAM (14.03 GB per card, plus 0.49 GB
for the MTP draft block), and a Python server in front of it speaks the OpenAI and Anthropic APIs, with tool calls for
agents.

The model file is ISTA-DASLab's GSQ-RCO **IQ3_XXS** build
([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
Apache 2.0): 3.25 bits per weight on average, a per-tensor mix of 13 GGUF types chosen by GSQ + RCO; ISTA reports 100.2%
of the BF16 model's task average. The model's 20B-parameter n-gram table (41 GB, BF16, used exactly as released) and the
token embedding (BF16, 1 GB) stay in system memory or on the SSD and never take VRAM. Setup also offers UkisAI's
**Swift** ([ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF),
Apache 2.0), a fine-tune of the same model trained to think for fewer tokens; it runs on the same engine at the same speed
with the same n-gram table, so switching downloads only its 15.5 GB of weights
([how the two compare](https://github.com/JahadTK/Project-Neo/wiki/Performance#swift-against-ista)).

The names from before 0.8.0 (`SOLO_*`, `libsolo_api.so`, `solo_cli`, `solo_server.py`) are gone in 0.10.0; a `SOLO_*` switch
that is still set is noted in the log and ignored
([the names](https://github.com/JahadTK/Project-Neo/wiki/Configuration#the-names-since-080)).

The [wiki](https://github.com/JahadTK/Project-Neo/wiki) has the long-form documentation; this page is the short version.

## What it can do

**Several cards, one port.** Each card keeps a complete copy of the model, so a request runs at full single-card speed
and the cards add up: three conversations at once decode at 114.4 tokens/s each on three cards, 341.9 tokens/s summed,
against 113.9 on one (greedy 300-token answers, prompt reading left out of both; at the model's own sampling settings 102.6
each and 306.8 summed). There is no limit in the server; use as many
cards as the computer has. A conversation parked on a card that is busy is handed to a free card in milliseconds and
continues there with the same answer and nothing read again. Agents that share a system prompt and tools no longer wait for each
other while a card is free (0.10.0). Cards can be added and taken off while the server runs.
[Several cards](https://github.com/JahadTK/Project-Neo/wiki/Several-Cards)

**Several conversations at once on one card.** Off by default; `./neo config slots 2` (up to 4) lets a card serve several
conversations side by side instead of one after the other. They share its speed, and a long prompt that comes in does not stop
the answers being written: the card moves between the two many times a second, and a setting says who goes first. An answer is the
same, to the last bit, whatever runs next to it. Of two that write together, one gets about 70% and the other about 50% of its
speed alone, so together the card gets through about 20% more work (30% with four). It suits several people on one card; coding
agents gain little.
[Several conversations](https://github.com/JahadTK/Project-Neo/wiki/Several-Conversations)

**Long conversations, and several of them.** The context can be 64K, 128K, 256K, 512K, 768K or 1M tokens (the model's own
limit), or any size in between; older parts of the conversation stay in system memory. A conversation that is set aside for another one is continued later without reading
it again (105K tokens: about half a second instead of about 100 seconds), and can be stored on the drive to survive a restart.
[Long conversations](https://github.com/JahadTK/Project-Neo/wiki/Long-Conversations)

**Memory.** 8 GB of system memory is enough, for one card or several: the 41 GB n-gram table is kept in memory if it fits
(about 46 GB free) and is otherwise read from an SSD, at nearly the same speed and with the same answers.
[Memory and the n-gram table](https://github.com/JahadTK/Project-Neo/wiki/Memory-and-the-n-gram-table)

**Images.** PNG, JPEG and WebP images in chat messages, off by default (`./neo config images on`). The card that
reads the prompt encodes them, about 0.6 seconds for a photo, in the memory it uses for prompts, so it costs no VRAM; an image is
encoded once per conversation.
[Images](https://github.com/JahadTK/Project-Neo/wiki/Images)

**A web page.** The server's own address in a browser shows live speed, cards, memory, drives and power, the recent
requests and a timeline, and the settings, and loads the model on a card or takes it off; with a small helper you install, also power limits, clocks and fan curves.
[Web page](https://github.com/JahadTK/Project-Neo/wiki/Web-Page)

**APIs.** OpenAI's chat completions, completions and Responses API (which Codex CLI uses) at `http://127.0.0.1:8094/v1`, and
Anthropic's Messages API (which Claude Code uses) at the same address (`base_url` without `/v1`), streamed and not.
[Setting up Claude Code, Codex CLI and the SDKs](https://github.com/JahadTK/Project-Neo/wiki/Setting-Up-Tools). Among them:

- **constrained output:** `response_format` with `json_object`, `json_schema`, `regex` or `grammar`, and strict tools
  whose arguments follow their schema. For JSON the schema is also shown to the model in one line at the end of the
  system message; `"instruct": false` in `response_format` leaves it out;
- **log-probabilities:** `logprobs` and `top_logprobs` (0 to 20), computed on the card from the row that chose the token;
- **`GET /metrics`:** the web page's figures in the Prometheus text format;
- **`GET /v1/models`** says what the model can do (context, reasoning levels, tools, images), for programs that ask.

[API](https://github.com/JahadTK/Project-Neo/wiki/API)

**Agents and tools.** Tool calls work as with OpenAI (`tools` in, `tool_calls` out, streamed or not, several in one answer)
and as with Anthropic (`tool_use` and `tool_result`). Reasoning comes back as `reasoning_content` or a `thinking` block;
on the Messages API the model reasons only if the request has a `thinking` field.
Control tokens inside a message, a file or a tool result are read as ordinary text, so they cannot end a message or pose
as another one. While a long prompt is read, a stream sends a sign of life every 10 seconds so clients do not time out.
[API](https://github.com/JahadTK/Project-Neo/wiki/API), [Loop guard](https://github.com/JahadTK/Project-Neo/wiki/Loop-Guard)

## Getting started

You need a Linux computer with a Tesla P100 16 GB and about 58 GB of free space, on an SSD if possible.

```bash
git clone https://github.com/JahadTK/Project-Neo.git
cd Project-Neo
./neo setup
```

Setup asks a few questions (which cards, which model file, where the models are or should go, the context size, port,
this computer only or the whole network, image input) and does the rest: it downloads the ready-made engine (37.7 MB), the
server's Python packages and the model (56.5 GB, or whatever part of it you do not have yet), checks everything, starts
the server and tests it. No compiler and no CUDA toolkit are needed. It never uses `sudo` and installs nothing outside
this folder, except the models if you choose another place for them. If it is interrupted, run it again and it continues.

Then:

```bash
./neo chat                       # a small chat in the terminal
```

or point any OpenAI-compatible program at `http://127.0.0.1:8094/v1`, or an Anthropic SDK at `http://127.0.0.1:8094`.

If something does not work, run `./neo doctor`. It checks the computer without changing anything and says what to do. Its
report holds no names or paths, so you can paste it into a GitHub issue.
[Troubleshooting](https://github.com/JahadTK/Project-Neo/wiki/Troubleshooting)

| | |
| --- | --- |
| card | one or more Tesla P100 16 GB, each with nothing else on it: Project Neo uses nearly all of a card's memory. Other cards do not work, and neither does the 12 GB P100. |
| system | 64-bit Linux with glibc (Ubuntu, Debian, Fedora, Rocky and others) and Python 3.9 or newer. Windows, WSL, macOS and Alpine are not supported. |
| driver | NVIDIA driver 525 to 580, with the proprietary kernel module. 580 is the last branch that supports the P100; newer ones do not, and neither do the packages ending in `-open`. |
| memory | 8 GB at least, the same for one card or three. About 46 GB free keeps the n-gram table in memory, which is fastest. |
| drive | an SSD. A hard disk is not suitable, unless the n-gram table fits into memory. |
| processor | any 64-bit Intel or AMD processor; nothing needs AVX2 (since 0.11.1 images are encoded on the card). |

A P100 that the computer does not show at all usually needs "Above 4G Decoding" turned on in the BIOS, and its power
cable, which is the processor (EPS) type.

Every question has an option for scripts (`./neo setup --yes --multi-gpu 0,1,2 --models /data/models --context 64K`;
`./neo setup --help` lists them), and `./neo setup --build` builds the engine from source with a pinned toolchain instead
of downloading it. Every push runs the tests that need no card on GitHub (`.github/workflows/tests.yml`);
`.github/ci/run.sh` runs the same steps by hand. [Installation](https://github.com/JahadTK/Project-Neo/wiki/Installation),
[Building from source](https://github.com/JahadTK/Project-Neo/wiki/Building-From-Source)

## Everyday use

| command | |
| --- | --- |
| `./neo start` | starts the server in the background and returns when it answers |
| `./neo stop` | stops it; an answer in progress gets a few seconds to finish |
| `./neo restart` | both; it checks first that the settings can start |
| `./neo status` | is it running, at which address, with which models; one line per card |
| `./neo test` | a quick test of the running server, with a tool call |
| `./neo logs` | the server's log (`-f` follows it) |
| `./neo config` | shows the settings; `./neo config context 768K` changes one; `./neo restart` applies it |
| `./neo config slots 2` | up to that many conversations at once on each card (1 to 4; 1 is the default) |
| `./neo config images on` | image input: finds or downloads the 0.9 GB image projector, after asking; `off` turns it off again |
| `./neo config variant swift` | the other model file (`ista` or `swift`): found if it is already here, otherwise only its 15.5 GB are downloaded, after asking; the n-gram table stays |
| `./neo setup` | asks the questions again, for example to change the card or the models folder |
| `./neo service on` | starts the server automatically (a systemd user service; off by default) |
| `./neo config load_at_start off` | the server starts with no model and leaves the cards free; `./neo load` (or Load on the web page) loads it, `./neo unload` takes it off again |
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
asks GitHub when you click it, and shows the release notes and the command if there is a newer version.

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

Tesla P100-PCIE-16GB cards at stock clocks (1328 MHz, 175 W limit), tokens per second, 64K context. One card: three runs
each, 0.10.1 and 0.10.2 alternating, a fresh server per run; texts by kind are held-out prompts (`bench/draft_kinds.py`).
Several cards: two runs each. "The model's sampling" is temperature 1.0, top-p 0.95, top-k 20, Neo's default.

| writing, one card | 0.10.1 | 0.10.2 | change |
| --- | ---: | ---: | ---: |
| mixed texts, the model's sampling, reasoning off | 97.9 | 115.5 | +18% |
| the same with reasoning on (default effort) | 89.9 | 105.6 | +17% |
| mixed texts, greedy | 116.9 | 123.4 | +5.6% |
| fresh text (`bench.py`), greedy | 108.8 | 115.2 | +5.7% |
| a code edit at temperature 1.0 / greedy | 183.3 / 201.6 | 189.7 / 198.5 | +3.5 / -1.5% |
| two / four conversations on one card (`slots`), all together | 113.9 / 122.9 | 124.3 / 134.1 | +9% |

Prompt reading is as in 0.9.0: 1033 / 1046 / 1052 tokens per second at 4K / 15K / 64K tokens (0.8.0: 897 / 896 / 894).

Several cards, one conversation or one prompt per card at once (`bench/cards.py`): the rate of each / the sum of the
rates. Writing and reading are measured apart: neither is in the other's figures.

| | 1 card | 2 cards | 3 cards |
| --- | --- | --- | --- |
| writing, fresh text, 300 tokens, greedy | 113.9 / 113.8 | 113.9 / 227.5 | 114.4 / 341.9 (3.00x) |
| the same at the model's sampling | 101.9 / 101.8 | 102.5 / 204.4 | 102.6 / 306.8 (3.01x) |
| writing a long answer, 2,048 tokens, greedy | 102.1 / 102.0 | 102.3 / 204.8 | 101.8 / 305.4 |
| reading a fresh 60K-token prompt (0.9.0) | 1051 / 1051 | 1050 / 2099 | 1045 / 3135 (2.98x) |

![Writing and prompt reading on one, two and three cards: the rate of each conversation or prompt, and the sum](docs/images/neo-unity-scaling.png)

Several conversations on one card (`slots`), all together, 64K context, short prompts / at 12K to 16K tokens of context (0.11.0,
greedy, three rounds). Each writes a different text, two of them code and two prose, and code is drafted better and written faster,
so the sums do not grow evenly. The last line compares each conversation with its own speed alone.

| conversations writing at once | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| tokens per second, summed | 135 / 121 | 144 / 129 | 156 / 139 | 155 / 135 |
| work done, one alone = 1 | 1 / 1 | 1.21 / 1.18 | 1.25 / 1.22 | 1.30 / 1.30 |

0.9.0 reads prompts with new kernels that issue fewer instructions for the same arithmetic. They change no result by a
single bit, so there was no quality to trade, and each has a switch back to 0.8.0's kernel. Writing uses none of them and is as
fast as before. Prompts are read at about the same speed whatever their length up to 64K tokens; a 60K-token prompt takes
about 57 seconds instead of 67.

Drafted tokens are accepted only when they match the model's own choice, but draft windows add up their floating-point
sums in a different order from single-token decoding, partly in half precision, so greedy text often differs in places
from a run without drafting, where two tokens are nearly tied
([Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics#drafting-and-exactness)).

The comparison with llama.cpp and with 2-card engines, perplexity, Swift against ISTA, and how each figure was measured:
[Performance](https://github.com/JahadTK/Project-Neo/wiki/Performance). What precision is used where, and the gates
behind it: [Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics).

## Credits

- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format and the quantization formats Project Neo
  reads, and the reference it is checked against. One header, `ggml-common.h`, is borrowed for the block layouts and
  grid tables (MIT, attributed in `engine/third_party/ggml/` and `THIRD_PARTY.md`).
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): the GSQ-RCO quantization, the IQ3_XXS file and the image projector.
- [UkisAI](https://huggingface.co/ukisai): Swift Qwen4-35B-A3B and its GSQ-RCO IQ3_XXS file.
- [Qwen](https://huggingface.co/Qwen): the Qwen4-35B-A3B model.
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100): `bench.py`, used for the `bench.py` row above, and
  the q4e engine in the 2-card comparison.
- The r/P100Users community, for the name.

More, with every borrowed file and its licence: [Credits and licences](https://github.com/JahadTK/Project-Neo/wiki/Credits-And-Licences).

## Licence

MIT, see `LICENSE`. The ready-made engine contains NVIDIA's CUDA runtime, which stays under NVIDIA's terms (`release/NOTICE.txt`). Third-party material is listed in `THIRD_PARTY.md`.
