# Project Neo Unity

![Project Neo Unity](docs/images/neo-unity-cover.png)

Project Neo is a CUDA inference engine for one model: Qwen4-35B-A3B on one or more Tesla P100 16 GB cards. It was
written from scratch for sm_60 and for this model's GGUF; it does not link ggml or llama.cpp (one ggml header is
borrowed for the quantized block layouts). Every weight the GPU multiplies sits in VRAM (14.03 GB per card, plus 0.49 GB
for the MTP draft block). It serves OpenAI-compatible requests, with tool calls for agents.

**Several cards, one port.** Each card keeps a complete copy of the model, so a request runs at full single-card speed
and the cards add up: three conversations at once decode at 101 tokens/s each on three cards, 304 tokens/s summed,
against 101 on one (prompt reading left out of both; see [Several cards](#several-cards)). Use as many cards as the
computer has. A conversation parked on a card that is busy with another one is handed to a free card
in milliseconds and continues there, with the same answer and nothing read again. Cards can be added and taken off while
the server runs, and one card gives the same answers as before.

**Images and a web page.** The model reads PNG, JPEG and WebP images in chat messages; the encoder runs on the CPU
and an image is read once per conversation ([Images](#images)). The server also serves a page at its own address: live
speed, cards, memory, drives and power, the recent requests and a timeline, the settings, and (if you turn it on) power
limits, clocks and fan curves ([The web page](#the-web-page)).

To install it: [Getting started](#getting-started).

The model file is ISTA-DASLab's GSQ-RCO **IQ3_XXS** build
([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
Apache 2.0): 3.25 bits per weight on average, a per-tensor mix of IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16 and F32 chosen by GSQ + RCO. ISTA reports 100.2% of the BF16 model's task
average. The model's 20B-parameter n-gram table (41 GB, BF16, used exactly as released) stays in system memory or on
the SSD and is read one row per token; it never takes VRAM. The token embedding (BF16, 1 GB) stays in system memory
too.

**Two model files to choose from.** Setup asks which one; ISTA's is the default. The second is UkisAI's **Swift**
([ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF), Apache
2.0), a fine-tune of the same model that its makers trained to think for fewer tokens, quantized with ISTA's GSQ-RCO
allocations. It runs on the same engine at the same speed and uses the same n-gram table, so switching downloads only
its 15.5 GB of weights. How the two compare here: [Swift against ISTA](#swift-against-ista).

The environment switches and binaries (`SOLO_*`, `solo_cli`, `solo_server.py`) still carry the project's early name;
renaming them is a later change.

## Getting started

You need a Linux computer with a Tesla P100 16 GB and about 58 GB of free space, on an SSD if possible.

```bash
git clone https://github.com/JahadTK/Project-Neo.git
cd Project-Neo
./neo setup
```

Setup asks a few questions (which cards, which model file, where the models are or should go, the context size, port,
this computer only or the whole network) and does the rest: it downloads the ready-made engine (26 MB), the server's Python packages and the
model (56.5 GB, or whatever part of it you do not have yet), checks everything, starts the server and tests it. No
compiler and no CUDA toolkit are needed. It never uses `sudo` and installs nothing outside this folder, except the models
if you choose another place for them. If it is interrupted, run it again and it continues.

Then:

```bash
./neo chat                       # a small chat in the terminal
```

or point any OpenAI-compatible program at `http://127.0.0.1:8094/v1`.

If something does not work, run `./neo doctor`. It checks the computer without changing anything and says what to do. Its
report holds no names or paths, so you can paste it into a GitHub issue.

### What you need

| | |
| --- | --- |
| card | one or more Tesla P100 16 GB, each with nothing else on it: Project Neo uses nearly all of a card's memory. Other cards do not work, and neither does the 12 GB P100. |
| system | 64-bit Linux with glibc (Ubuntu, Debian, Fedora, Rocky and others) and Python 3.9 or newer. Windows, WSL, macOS and Alpine are not supported. Setup was tested in clean images of Ubuntu 22.04 and 24.04, Debian 12, Fedora 45 and Rocky Linux 9. |
| driver | NVIDIA driver 525 to 580, with the proprietary kernel module. 580 is the last branch that supports the P100; newer ones do not, and neither do the packages ending in `-open`. |
| memory | 8 GB at least, the same for one card or three: the 41 GB n-gram table is shared by every card and counted once. With about 46 GB free (a 64 GB computer) it is kept in memory, which is fastest; with less, it is read from an SSD, which is nearly as fast. See [Memory](#memory). |
| drive | an SSD. A hard disk is not suitable, unless the n-gram table fits into memory. |
| processor | any 64-bit Intel or AMD processor; AVX2 is not needed. |

A P100 that the computer does not show at all usually needs "Above 4G Decoding" turned on in the BIOS, and its power
cable, which is the processor (EPS) type.

### Options for scripts

Every question has an option: `./neo setup --yes --gpu 0 --models /data/models --context 64K --port 8094 --local`, and
`--multi-gpu 0,1,2` for several cards, `--variant ista|swift` for the model file.
`--ngram DIR` keeps the 41 GB n-gram table in another folder or on another drive, `--find` searches all drives for the
model files, `--no-download` stops if a model file is missing, `--network --api-key KEY` opens the server to the network.
`./neo setup --help` lists them all.

### Building the engine yourself

`./neo setup --build` builds the engine from the source in this folder instead of downloading it. It first asks, then
downloads a compiler, CMake and CUDA 12.6 (about 250 MB, pinned by SHA-256 in `setup/toolchain-linux-64.lock`) into
`.neo/toolchain`; the system and the driver stay as they are. The ready-made file is made the same way
(`release/pack.sh`), and its SHA-256 is pinned in `setup/engine.json`.

With your own CUDA 12.x and a host compiler it accepts (gcc 13 or older for 12.6), `engine/build.sh` still works:

```bash
CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=g++-13 engine/build.sh     # into engine/build
```

## Memory

The model's 41 GB n-gram table never goes to the card. `ngram` in the settings says where it is read from:

- `auto` (default): `ram` if it fits with room to spare (about 46 GB free), else `drive`. Each start says which and why.
- `ram`: the whole table is kept in memory.
- `drive`: only the rows in use are read from the drive, about 4 KB each.

The answers are the same either way. Change it with `./neo config ngram drive`, or in setup with `--ngram-in drive`.

Measured with a limit on the server's memory, the model files on a SATA SSD (Crucial MX500) and not in memory beforehand,
tokens per second:

| | table in memory | from the SSD, limit 8 or 16 GB |
| --- | ---: | ---: |
| reading a 36.6K-token prompt | 933 | 830 |
| time until its answer starts | 39 s | 44 s |
| writing, fresh text, three prompts | 96, 104, 126 | 91, 97, 119 |
| loading the model | 15 s (files already in memory) | 45 - 47 s |

8 and 16 GB gave the same figures. The server also ran at the same speed with limits of 4 and 3 GB; the system needs its
own memory on top, so 8 GB is a sensible minimum for the computer. Larger computers that cannot hold the table (32 or
48 GB) were not measured separately. Forcing `ram` where the table does not fit is the slowest
choice: 270 tokens per second for the same prompt at 16 GB.

That prompt took about 174,000 small reads from the SSD, and each written token takes about 20 until its rows have been used
before. A hard disk manages one or two hundred such reads per second, so it would need many minutes for a prompt like this
one: it is not suitable for `drive`.

With the context set to 768K and the files on an NVMe SSD (12,000 random 4 KB reads per second one at a time, 208,000 at 32
at a time), the same tests as under [Results](#results):

| | table in memory | from the SSD, limit 8 GB |
| --- | ---: | ---: |
| reading a 38.8K-token prompt | 930 | 878 |
| writing, fresh text | 102.9 | 99.2 |
| writing after the long read | 87.0 | 84.9 |

**What the server itself takes,** next to the n-gram table: about 1 GB (1.5 GB with the table on the drive), plus about
1.2 GB for every 100K tokens of conversation: the running one and those set aside. So a full 768K conversation takes about
10 GB, or about 52 GB together with the table in memory. With 8 GB in all, keep to the 64K context.

## Long conversations, and several of them

```bash
./neo config context 768K
./neo restart
```

The context can be 64K, 128K, 256K, 512K or 768K. The newest part of the conversation is on the card; older parts are in the
computer's memory and are read from there as they are needed. Short prompts are as fast as with 64K (see
[Results](#results)). With the context really full, measured once each while other jobs were running:

| tokens already in the conversation | reading | writing |
| --- | ---: | ---: |
| 131K | 878 | 89 - 109 |
| 262K | 828 | 87 - 90 |
| 512K | 781 | 74 - 84 |
| 760K | 734 | 70 - 73 |

Only what is new is read, so the wait for an answer depends on the new message, not on the conversation:

| seconds until the answer starts | 2K new tokens | 8K | 32K |
| --- | ---: | ---: | ---: |
| after 100K tokens | 2.4 | 9.5 | 38 |
| after 512K tokens | 3.1 | 12.1 | 49 |

Reading 760K tokens at once takes 17 minutes. Codes hidden at four depths of a prompt of about 750K tokens were found 4 out
of 4 times.

**Several conversations.** When a request belongs to another conversation, the current one is set aside in memory and
continued later without reading it again: coming back to 105K tokens takes about half a second instead of two minutes.
Conversations with the same long system prompt share it. One answer is still written at a time.

- `conversations_ram`: how much memory they may take, in GB. `auto` (default) is half of what is left next to the n-gram
  table and the system; `0` turns it off. The one unused for longest goes first.
- `conversations_disk`: GB on the drive for those that no longer fit; `0` (default) is off. These survive a restart. The files
  hold the text of your conversations, readable only by you; they are in `.neo/conversations` or `conversations_folder`.
  With several cards they share that one place, so a stored conversation continues on whichever card is free.

```bash
./neo config conversations_disk 50
```

`GET /stats` shows what is set aside. Continued answers are the same as if the conversation had never been set aside.

## Several cards

```bash
./neo setup --multi-gpu 0,1,2      # or later: ./neo config gpus 0,1,2 && ./neo restart
```

Cards can also be added and taken off while the server runs, from the web page ("Load the model here" on a free P100,
or the Cards setting on the Advanced tab): the new card loads in about 15 seconds while the others keep writing at full
speed, and a card taken off first hands its conversations to the others, which continue them without reading them
again. `gpus` in `neo.conf` follows. Since 0.6.1 the server always runs this way, even on one card.

Each card keeps a complete copy of the model, so a request never spans cards: it decodes at the single-card speed, and
the cards' decode rates add up. N conversations at once, one per card, 64K context, greedy (`bench/cards.py`):

| cards | conversations at once | decode rate of each | sum of the decode rates |
| --- | ---: | ---: | ---: |
| fresh text, 300-token answers | | | |
| 1 | 1 | 100.9 tokens/s | 100.7 tokens/s |
| 2 | 2 | 101.1 tokens/s | 201.5 tokens/s (2.00x) |
| 3 | 3 | 101.8 tokens/s | 304.3 tokens/s (3.02x) |
| a long answer, 2,048 tokens | | | |
| 1 | 1 | 94.3 tokens/s | 94.3 tokens/s |
| 2 | 2 | 94.7 tokens/s | 189.3 tokens/s (2.01x) |
| 3 | 3 | 94.5 tokens/s | 283.4 tokens/s (3.01x) |

What the two columns mean, and what is left out of both:

- **decode rate** is what one answer is written at: the tokens it generated divided by the time spent generating them,
  measured per request by the server. The time to read the prompt is not in it. It is the same on one card and on
  three, because a request never spans cards.
- **sum of the decode rates** is what all the cards write together: every token generated inside the common decode
  window, divided by the window's length. The window runs from the moment the last conversation produced its first
  token to the moment the first one produced its last, so all of them are decoding in it and none is reading its prompt.
- **prompt reading** is a separate rate (prompt tokens over the time to the first token) and is in neither column; see
  [Results](#results) for long prompts.

Each figure is the mean of two clean runs, each on a freshly started server with nothing else running on the machine.
The third card sits on PCIe x8 and is as fast as the two on x16 (100.7 tokens/s fresh, 94.6 long, alone). Greedy
answers that are the same on every card in the long case occasionally differ by a few words between cards in the fresh
case, through drafting (see [Numerics](#numerics)); the token counts are the same.

If you measure end to end instead (all tokens over the wall time, prompt reading included), three cards give 271
tokens/s on the fresh test: lower, because each round also waits for the prompts to be read. The 275 tokens/s that
0.5.0 gave for three cards was a figure of that kind, with prompt reading counted in; the decode rates summed are 304.

![Decode rate of each conversation and the sum of the decode rates as the cards are added](docs/images/neo-unity-scaling.png)

The measurements above are from three cards because that is how many the test machine has; there is no limit in the
server. Each card is one worker thread with its own copy of the model, so the sum of the decode rates grows with the
number of cards until the computer runs out of cards, PCIe lanes or memory for the shared conversation store.

With more conversations than cards they wait their turn, and the cards still add up. Requests are served in the order
they arrived, as before. `./neo status` shows a line per card, with the requests each served.

**Conversations move between cards.** A conversation parked on a card that is now busy with another one is handed to a
free card and continues there: 7 ms for 50,000 tokens, 35 ms for 250,000, and nothing is read again.

![A conversation moves to a free card](docs/images/neo-unity-handover.png)

The answer is the same as if the conversation had never moved. If it cannot be handed over (it was evicted, or too
little of it matches), the new card reads the prompt again: correct, just slower.

How it works, in short: one process, one worker thread per card, one conversation store for all of them (pinned memory,
4,096-token pages), so a parked conversation is a list of pages any card can pick up. The server decides which card
serves a request by the conversation it belongs to: the first 512 tokens after the system prompt, or an
`X-Conversation-Id` header if the client sends one. That is only a hint for routing; the engine still matches
conversations by their longest common token prefix, so a wrong hint costs a handover, never a wrong answer.

## Everyday use

| command | |
| --- | --- |
| `./neo start` | starts the server in the background and returns when it answers |
| `./neo stop` | stops it; an answer in progress gets a few seconds to finish |
| `./neo restart` | both |
| `./neo status` | is it running, at which address, with which models; one line per card |
| `./neo test` | a quick test of the running server, with a tool call |
| `./neo logs` | the server's log (`-f` follows it) |
| `./neo config` | shows the settings; `./neo config context 768K` changes one; `./neo restart` applies it |
| `./neo config images on` | image input: finds or downloads the 0.9 GB image projector, after asking; `off` turns it off again |
| `./neo config variant swift` | the other model file (`ista` or `swift`): found if it is already here, otherwise only its 15.5 GB are downloaded, after asking; the n-gram table stays |
| `./neo setup` | asks the questions again, for example to change the card or the models folder |
| `./neo service on` | starts the server automatically (a systemd user service; off by default) |
| `http://127.0.0.1:8094/` | the web page: the server's own address in a browser (see [The web page](#the-web-page)) |
| `sudo ./neo hardware enable` | the web page's Hardware tab: power limits, clocks and fans (`disable`, `status`; off by default) |
| `./neo uninstall` | removes what setup made; the models only if you say so separately |

The settings are in `neo.conf`, a small text file. After a restart of the computer, run `./neo start` again, or turn the
service on.

## The web page

Open the server's address in a browser: `http://127.0.0.1:8094/` on the computer itself, or its network address from
another device if the server is open to the network. It is dark, refreshes every second, and works on a phone.

![The web page](docs/images/neo-web-monitor.png)

- **Monitor:** what the cards write now and how fast prompts were read, drafting, parked conversations; the processor,
  memory, the drives (how full the space for stored conversations is, and their activity) and power (cards and
  processor, and tokens per watt-hour); every card in the computer; the queue, the latest requests (click one for its
  details, or open the last 100) and a timeline of what each card did over the last 1 to 60 minutes. Each panel opens
  a pop-up with more: every processor thread, each drive, each card's clocks, link and limits. A free P100 offers
  "Load the model here": the model loads there in about 15 seconds while the other cards keep serving. A card's
  pop-up has "Take the model off this card", which first moves its conversations to the other cards.
- **Advanced:** the settings of `neo.conf`, each with an explanation. The Cards setting applies while the server runs (see
  [Several cards](#several-cards)). A setting marked *restart* waits for "Apply and restart"; if answers are being written or conversations are parked then, the page asks first: restart after the
  answers or now, and whether to store the parked conversations on the drive so they continue afterwards (those of
  2,048 tokens or more). More engine options (drafting, the loop guard, prompt reading, image limits, the model name apps
  see) are under "More engine options". The server's log is at the bottom.
- **Hardware:** power limit, clock cap and low idle clocks of the cards; the processor's boost, governor and power limit;
  and each fan on the board: its own curve, a fixed speed, or a curve you drag on a temperature you choose, with full
  speed above a temperature as a safety. Changes apply at once; "Save for boot" keeps them. This needs a small helper
  that runs as the administrator, off until you install it:

  ```bash
  sudo ./neo hardware enable            # --dry-run: try the page, change nothing
  sudo ./neo hardware disable           # fans back to the board, cards to stock clocks
  ```

  Other tools that set fans or clocks (fancontrol, CoolerControl) would fight with it; `enable` says so if it finds one.

With an API key set, the page asks for it before it shows anything; "Remember it on this device" keeps it in that
browser. A server open to the network without a key is allowed, and the page and `./neo start` warn about it.

The page's data is at `GET /neo/stats` (and `/neo/settings`, `/neo/log`), with the same key as the API.

## Updating

```bash
./neo update
```

shows what is new and asks. The new version is downloaded, checked and tested on your card before anything is replaced; if
it fails, the installed version stays and is started again. Models and settings are kept; a setup from before 0.5.1
keeps the ISTA file, and `./neo config variant swift` switches afterwards if you want to. A conversation stored by one
model file is never continued by the other: its stored state is tied to the file, so after a switch it is read again. `./neo update --rollback` goes
back to the version before. Project Neo never looks for updates by itself.

**From 0.5.1,** run this once first, in your Project-Neo folder:

```bash
echo '* -text' >> .git/info/attributes
```

0.5.1 stored five files with Windows line endings while asking git for Linux ones, so its `./neo update` finds them
"changed by hand" and stops. Nobody changed them; this line tells git to compare them as they are. Versions from 0.6.0
on ignore such differences by themselves.

**From a version without `./neo`** (before 0.3.0), run these two once, in your Project-Neo folder:

```bash
git stash && git pull
./neo setup
```

(`git stash` puts aside files you may have changed; `git stash pop` brings them back.) Setup finds the models you already
have and asks before it uses or downloads anything. Starting the server by hand with `server/run.sh` still works.

## Agents and programs

The server speaks the OpenAI chat completions API at `http://127.0.0.1:8094/v1`. The model name can be anything; the API
key only matters if you set one. One request runs at a time on each card; others wait their turn, and a client that
disconnects gives up its place.

- **Tool calls** work as with OpenAI: `tools` in, `tool_calls` out, streamed or not, several in one answer, arguments in
  the types the tool's schema asks for. In a stream, each call arrives in one piece when it is complete. `tool_choice`:
  `auto`, `none`, `required` or a named function; `parallel_tool_calls: false` gives one call at a time. Text that is not
  a complete, well-formed call to one of your tools comes back as text.
- **Reasoning** comes back as `reasoning_content`. Clients that send it back with the history keep the model's reasoning in
  the conversation, as the model expects, and later turns have less to read again.
- **Long prompts:** a stream answers at once and sends a comment line every 10 seconds while the prompt is read, so
  clients do not time out. Without `stream`, set a long timeout: 60K tokens take about a minute to read.
- **Network access:** the server listens on this computer only, unless you choose otherwise in setup or on the web page.
  An API key is advised then (`Authorization: Bearer KEY`); without one, anyone on the network can use the server. The
  connection is not encrypted; use it in networks you trust, or behind a proxy with TLS.
- **Text stays text:** control tokens such as `<|im_end|>` inside a message, a file or a tool result are read as ordinary
  characters, so they cannot end a message or pose as another one. `/v1/completions` takes raw prompts, control tokens
  included.
- **Images:** `image_url` parts with PNG, JPEG or WebP, when image input is on; see [Images](#images).
- Not supported: `n` above 1, `logprobs`, `response_format` (ignored).

Endpoints:

- `POST /v1/chat/completions`: see above.
- `POST /v1/completions` and `POST /completion` (llama.cpp style, with llama.cpp-style `timings`).
- `GET /v1/models`, `GET /health` (also how many requests are running and how many wait), `GET /stats` (cumulative decode
  steps, drafted, accepted and emitted tokens; the context size, the batch, and the free VRAM now and when the server
  became ready; with several cards, one line per card with the requests it served and the conversations it took over or
  handed on).

Request fields: `max_tokens` (or `max_completion_tokens`, `n_predict`), `temperature`, `top_p`, `top_k`, `min_p`,
`seed`, `stop`, `stream`, `stream_options.include_usage`, and:

- `reasoning_effort`: `off`, `low`, `high` or `xhigh` (also `none`, `minimal`, `medium`, `max` as aliases), or
  `chat_template_kwargs: {"enable_thinking": false}`. The server default is `xhigh` (`./neo config reasoning low`).
- `loop_guard`: see [Loop guard](#loop-guard).
- `return_progress: true` with `stream`: chunks with `prompt_progress` (`total`, `cache`, `processed`, `time_ms`) while the
  prompt is read, as llama-server has them.

Sampling defaults come from the GGUF's `general.sampling.*` keys when present (otherwise temperature 1.0, top-p 1.0,
top-k off). `usage.prompt_tokens_details.cached_tokens` says how much of the prompt did not have to be read again.

## Images

The model reads images: PNG, JPEG and WebP (lossy or lossless) in chat messages, several per message and per conversation. Turn it on in setup, or
later with `./neo config images on`, which downloads the image projector (`mmproj-Qwen4-35B-A3B-BF16.gguf`, 0.9 GB, from
the ISTA-DASLab release at the same pinned revision as the model, SHA-256 checked) and `./neo restart`. It is off by
default; off, nothing of it loads and text answers are byte for byte what they were.

```json
{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What does this chart show?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}]}]}
```

- **Where it runs:** the image encoder (447M parameters) runs on the CPU, inside the server, so every card keeps all its
  VRAM for the text model and one encoder serves all the cards. It takes about 2 GB of system memory.
- **Sizes:** each image is resized as the model's own processor does it, to a multiple of 32 pixels, and becomes one token
  per 32x32 pixels: a 320x240 image is 80 tokens. Larger images are scaled down, keeping their shape, to at most 480
  tokens (about 700x700 pixels), so that one encodes in seconds; the setting `image_max_tokens` (64 to 768) changes the cap.
- **Encode time**, i9-7900X (10 cores), by image size: 320x240 0.8 s; 768x576 (432 tokens) 5.8 s; 1024x768 and 1920x400
  (scaled to 450 and 480 tokens) 6.1 and 6.7 s. That is with AVX-512; with AVX2 only, about 15% more. The encoder picks the
  best the CPU has when it starts. `timings.image_encode_ms` in each response says what it took.
- **Never twice:** an image is encoded when its part of the prompt is read, and only then. A conversation that goes on, or
  comes back after another one, or moves to another card, keeps its images where they were read; `timings.images_reused`
  counts them. Recently encoded images are also kept for a while (`image_cache_mb`, 256 MB), so the same picture in a
  new conversation is not encoded again either.
- **Images are data URLs** (`data:image/png;base64,...`, or `image/jpeg`, `image/webp`). Transparency is ignored, as
  the model's own processor ignores it. The server fetches `http(s)` URLs only with `./neo config image_fetch on`; it
  never does by default, because a server that fetches URLs for its clients can be made to reach addresses they cannot.
  Files up to 20 MB (`image_max_mb`). `image_threads` sets the encoder's threads. All of these are on the web page too;
  `image_fetch` and `image_max_mb` apply without a restart.
- **What is refused,** with a 400 that names the image: GIF, animated WebP and other formats (convert them to PNG, JPEG
  or WebP), a file that is cut off or damaged, more than 50 megapixels, a side over 32,768 pixels or sides more than 200
  times apart, and
  images in other than user messages. An image that cannot be read always fails the request; it is never dropped.
- A conversation with images is stored, parked and handed between cards like any other.

## Running by hand

`server/run.sh [CTX] [GPU] [PORT] [server args]` runs the server in the foreground on one card;
`server/run_unity.sh [CTX] GPUS [PORT] [server args]` does the same for several
(`server/run_unity.sh 65536 0,1,2 8094`). Both use the models, engine and Python packages of `./neo setup` if there are
any, or `NEO_MODEL` (split 1; split 2 must be next to it), `engine/build` and `PYTHON` (with `jinja2` and `tokenizers`).

The model files are
[`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)
(15.5 GB) and
[`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf)
(41 GB). The IQ3_XXS file is split 1 of 2 and the n-gram file is its split 2; by hand, link it next to split 1:

```bash
cd /path/to/models
ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

## Results

All numbers are from one Tesla P100-PCIE-16GB at stock clocks (1328 MHz, 175 W limit), tokens per second.

![Project Neo against llama.cpp on the same card](docs/images/neo-unity-speed.png)

| test | Project Neo, 64K context | llama.cpp d264076 | ratio |
| --- | ---: | ---: | ---: |
| writing, fresh text | 101.1 | 44.4 | 2.3x |
| code edits (a .py file repeated with a change) | 157.7 | 57.7 | 2.7x |
| doc edits (a .md file repeated with a change) | 164.5 | 62.0 | 2.7x |
| reading a 38.8K-token prompt | 920 | 395 | 2.3x |
| writing after the long read | 86.7 | 33.1 | 2.6x |
| reading a 2K / 8K-token prompt | 854 / 918 | 522 / 506 | 1.6x / 1.8x |

These are the 0.5.0 numbers, measured against 0.4.0 on the same card in four alternating runs: fresh decode is within
0.03% of 0.4.0, and the rest is unchanged. The 768K-context column of 0.4.0 was measured separately and is not repeated
here; a 768K context costs nothing measurable in speed (see [Long conversations](#long-conversations-and-several-of-them)).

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
| writing, fresh text | 101.1 | 149.6 | 158.4 |
| code / doc edits | 157.7 / 164.5 | 308 / 333 | 321 / 339 |
| reading a 38.8K-token prompt | 920 | 1884 | 2116 |
| writing after the long read | 86.7 | 131 | 129 |

The 2-card engines run a different file, Unsloth's UD-Q4_K_XL GGUF of the same model, because neither of them can
load IQ3_XXS. So this is not a like-for-like comparison of engines: it shows what one card does next to two. Those two
engines split one request across both cards, which makes each request faster; Project Neo keeps a whole copy on each
card, which makes more requests at once faster instead (see [Several cards](#several-cards)).

### Perplexity

512-token chunks, the second half of each chunk scored (llama-perplexity's method, `bench/ppl_compare.sh`):

| text | Project Neo | llama.cpp |
| --- | ---: | ---: |
| llama.cpp ggml-cuda source (`bench/texts/ggml-cuda-12.files`) | 2.2014 | 2.2022 ± 0.031 |
| Vim's `version9.txt` | 3.3893 | 3.3880 ± 0.052 |

### Swift against ISTA

![Swift against ISTA on one Tesla P100](docs/images/neo-swift.png)

The two model files setup offers, on the same card with the same settings. Thinking was measured on 54 prompts with
reasoning on (greedy, reasoning effort xhigh): the 24 reasoning prompts of `bench/hesitation_prompts.json` and 30
original prompts with known answers (`bench/known_answers.json`), tokens counted with the model's tokenizer
(`bench/variants.py`).

| | Swift | ISTA |
| --- | ---: | ---: |
| reasoning tokens per answer, mean / median | 795 / 192 | 851 / 236 |
| reasoning tokens, the 24 open tasks | 1,579 | 1,731 |
| reasoning tokens, the 30 known-answer tasks | 169 | 146 |
| answer tokens after the reasoning, mean | 522 | 643 |
| time to the whole answer, mean | 12.7 s | 14.4 s |
| known answers right | 30 of 30 | 30 of 30 |
| perplexity, ggml-cuda source / Vim's `version9.txt` | 2.1832 / 3.3216 | 2.2014 / 3.3893 |
| decode rate, fresh text / a 2,048-token answer | 100.8 / 93.2 | 101.3 / 94.6 |

Swift's makers report about half the thinking on their benchmarks. On these prompts Swift reasoned 7% less on average
(shorter on 34 of 54; the per-prompt ratio has a median of 0.95), wrote shorter answers and was done 12% sooner, with
every known answer right for both. On the easy known-answer prompts it reasoned a little more than ISTA. Its perplexity
is slightly lower on both texts. The speed is the same within 1.5%, as it should be with the same engine.

## How it was measured

- Speed: upstream Scream-P100's `bench/bench.py` (Megla123/Scream-P100), one slot. Its tests: `fresh` (12 new
  prompts, 300 tokens each, greedy, reasoning low), `edit` (the model repeats a Python file and a Markdown file with
  a small change; drafting pays here), `long` (one cold read of ~38.8K tokens, then up to 200 tokens). The 2K and 8K
  prompt rates come from `bench/ctx_speed.py`.
- Clean A/B on one card: a freshly started server for each run, the builds alternating (A B A B), the mean of two
  runs (`bench/ab.sh`, `bench/abn.sh`, `bench/prompt_ab.sh`). Warm: the n-gram table already in the page cache.
  Project Neo's loop guard off for speed runs.
- Nothing else was running on the machine during Project Neo's runs. The 2K and 8K prompt rates are
  means of two cold starts; a 2K prompt varies a few percent from start to start.
- Machine: Core i9-7900X, 92 GB DDR4, P100 at PCIe x16. The 2-card engines were measured one at a time on the same
  machine, the day before.
- Several cards: three P100s (the third on PCIe x8), 64K context, greedy, `bench/cards.py`. N identical conversations
  started together, one per card, streamed; each one's decode rate from the server's timings, the sum over the common
  decode window, counted with the model's tokenizer. Two clean runs per card count, a fresh server for each. The
  handover figures are the move itself, from `/stats`, with a 768K context on two cards.

## Environment switches

For tests and comparisons; normal use needs none of them.

| switch | default | what |
| --- | --- | --- |
| `SOLO_BATCH` | unset | prompt tokens per forward call, same as `--batch`; unset chooses 2048, 1024 or 512 (see [VRAM and context size](#vram-and-context-size)) |
| `SOLO_LOOP_GUARD` | `nudge` | server default for the loop guard (`off`, `report`, `nudge`, `end_reasoning`, `stop`) |
| `SOLO_LOOP_ESCALATE` | `8192` | with `nudge`: end the reasoning if a loop goes on this many tokens after detection (0: never) |
| `SOLO_DRAFT_SET` | `engine/data/draft_set_qwen4.txt` | the MTP draft vocabulary: the 64K tokens the model generates most (`bench/draft_corpus.py`, `bench/draft_set.py`); empty means token ids 0..65535 |
| `SOLO_NGRAM` | `ram` | `ssd`: the n-gram table stays on the drive and its rows are read as needed (see [Memory](#memory)); `./neo` sets it |
| `SOLO_NGRAM_WARM` | `1` | with `SOLO_NGRAM=ram`: page the n-gram table and token embedding into the page cache in the background at load |
| `SOLO_CALIBRATE` | `1` | measure draft costs at load; `0` uses fixed costs, for repeatable drafting in A/B tests of outputs |
| `SOLO_GEMM_H2` | `1` | half2 prompt GEMM (see [Numerics](#numerics)); `0` restores the fp32 GEMM |
| `SOLO_GEMM_N` | `1` | the k_gemmN family of prompt GEMMs; `0` restores the earlier half2 kernel |
| `SOLO_HALF2` | `1` | half2 for verify windows of 2-16 tokens; `0` restores fp32 |
| `SOLO_ATTN_S`, `SOLO_GDN2` | `1` | sparse prompt attention and the two-kernel prompt GDN; `0` restores the older kernels |
| `SOLO_GN_L`, `SOLO_GN_D64`, `SOLO_GN_D128`, `SOLO_GN_Q128`, `SOLO_GN_KSD`, `SOLO_D2L` | `1` | newer prompt GEMM kernels, tile sizes and weight layouts; `0` turns each off |
| `SOLO_ETINY` | `8` | a separate GEMM for expert tiles of at most this many tokens; `0` turns it off |
| `SOLO_ATTN_CELLS` | `80` | selected cells per block in the decode attention (see [Numerics](#numerics)); `0` splits the work by position, as before |
| `SOLO_IDX_T`, `SOLO_GDN4`, `SOLO_HC_TAIL`, `SOLO_MTP_KV` | `1` | the newer indexer, decode GDN, decode hc chain and MTP catch-up; `0` restores the older ones |
| `NEO_GPUS` | unset | the cards for `server/run_unity.sh` when `--gpus` is not given; `./neo` sets it |
| `NEO_POOL_DEBUG` | unset | `1` logs every routing decision and handover to the server log |
| `SOLO_VISION_MAX_TOKENS` | `480` | the most tokens one image becomes; `./neo` sets it from `image_max_tokens` (see [Images](#images)) |
| `SOLO_VISION_MAX_PIXELS` | `50000000` | the largest image accepted, in pixels |
| `SOLO_VIS_THREADS` | physical cores | threads of the image encoder |
| `SOLO_VIS_ISA` | unset | `avx2` or `scalar`: a lower instruction set for the image encoder than the CPU has, for comparisons |
| `SOLO_VIS_PROF` | unset | `1`: the image encoder's time per part (matmuls, attention, the rest) in the server log |

`engine/build/solo_cli` runs the engine without the server (prompt logits, greedy generation, timing, perplexity).

## VRAM and context size

The default is a 64K context (65,536 tokens), with prompts read 2,048 tokens at a time (the batch). All GPU memory is
reserved while the server starts, before it reports ready (`solo: ready: all VRAM reserved, ...` in its log). Nothing
more is allocated after that, so a running server cannot run out of VRAM. On a P100 with nothing else on the card, 425 MiB
stay free at 64K and about 160 MiB at 768K.

- The K/V cache of older tokens (about 12 KB a token) lives in system memory; the card keeps the newest ones and those used
  recently, in whatever space the context's index leaves: about 100K tokens while a 768K context is nearly empty, about 9K
  when it is full. This moves data and changes no arithmetic: logits and texts are bit-identical to a run that keeps
  everything on the card, checked up to 94K tokens, and at 257K between two very different amounts on the card.
- The batch is chosen at startup: 2,048 if it fits, else 1,024, else 512, with a line in the log saying why. Prompts
  read about 5% slower at 1,024 and about 20% slower at 512; writing speed is about the same.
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
| `neo`, `setup/` | the `./neo` command: setup, start and stop, doctor, update |
| `server/` | the OpenAI-compatible server: `solo_server.py` (one card), `multi_gpu_server.py` (several), `pool.py` (routing and handover), `images.py` (image input), its tests, and `run.sh` |
| `server/web/`, `server/monitor.py` | the web page and what it reads (`telemetry.py`: cards, processor, memory, drives) |
| `server/neo_hardware.py` | the Hardware tab's root helper (`sudo ./neo hardware enable`) |
| `release/` | how the ready-made engine is built and packed, and its notice |
| `bench/` | speed, perplexity and quality scripts (settings in `bench/env.sh`), texts, the draft corpus and raw results |
| `bench/charts/` | the scripts that draw the images in `docs/images/` (`unity_charts.py` for the ones on this page) |
| `docs/` | `UNITY-PLAN.md`: how the several-card server works, and every measurement behind it |

The bench scripts read their paths from the environment (`bench/env.sh`): `NEO_MODEL`, `PYTHON`, `CUDA_HOME`,
`BENCH_PY` (the path to upstream Scream-P100's `bench/bench.py`), `STRATA_DIR` (the Strata v0.2.9 checkout bench.py
reads its texts from), `LLAMA_CPP_BIN` (llama.cpp's `build/bin`, for `bench/llama_ref.sh` and
`bench/ppl_compare.sh`), `NEO_DATA` (token files for the precision gates) and `NEO_OUT` (results).

The images are drawn by `bench/charts/unity_charts.py` (`python bench/charts/unity_charts.py`). It needs Pillow
and the Windows fonts Georgia and Consolas; set `BENCH_FONTS` to the folder holding them if it is not
`C:\Windows\Fonts`.

## Credits

- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format and the quantization formats Project Neo
  reads, and the reference it is checked against. One header, `ggml-common.h`, is borrowed for the block layouts and
  grid tables (MIT, attributed in `engine/third_party/ggml/` and `THIRD_PARTY.md`).
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): the GSQ-RCO quantization and the IQ3_XXS file.
- [UkisAI](https://huggingface.co/ukisai): Swift Qwen4-35B-A3B and its GSQ-RCO IQ3_XXS file.
- [Qwen](https://huggingface.co/Qwen): the Qwen4-35B-A3B model.
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100): `bench.py`, used for every speed number here, and
  the q4e engine in the 2-card comparison.
- The r/P100Users community, for the name.

## Licence

MIT, see `LICENSE`. The ready-made engine contains NVIDIA's CUDA runtime, which stays under NVIDIA's terms (`release/NOTICE.txt`). Third-party material is listed in `THIRD_PARTY.md`.
