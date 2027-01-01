# Project Neo

![Project Neo](docs/images/neo-unity-cover.png)

Project Neo runs one model, **Qwen4-35B-A3B**, as fast as it can on one or more **Tesla P100** cards (16 or 12 GB). It is a CUDA engine written from scratch for this
card and this model, with a server in front of it that speaks the OpenAI and Anthropic APIs.

**[Get started](#getting-started)** · **[Results](#results)** · **[Wiki](https://github.com/JahadTK/Project-Neo/wiki)** · **[Changes](CHANGELOG.md)**

## What it does

- **[Any model on any card](https://github.com/JahadTK/Project-Neo/wiki/Models)**, or on two cards that work as one, side by side at one address.
- **[Copies on several cards](https://github.com/JahadTK/Project-Neo/wiki/Several-Cards)**, whose speeds add up. Conversations move to a free card by themselves.
- **[Several conversations at once](https://github.com/JahadTK/Project-Neo/wiki/Several-Conversations)** on a card, up to four. A long prompt does not stop the others.
- **[Long conversations](https://github.com/JahadTK/Project-Neo/wiki/Long-Conversations)**, up to 1M tokens. One that was set aside goes on without being read again, also after a restart if you like.
- **[APIs](https://github.com/JahadTK/Project-Neo/wiki/API)** of OpenAI (chat, completions, Responses) and Anthropic (Messages), with tool calls, constrained output, log-probabilities and a limit for the reasoning.
  [Claude Code, Codex CLI and the SDKs](https://github.com/JahadTK/Project-Neo/wiki/Setting-Up-Tools) work with it.
- **[Images](https://github.com/JahadTK/Project-Neo/wiki/Images)** in messages: PNG, JPEG and WebP.
- **[A web page](https://github.com/JahadTK/Project-Neo/wiki/Web-Page)** with live speeds, all settings, loading of models and updates.

## Models

| | size | |
| --- | ---: | --- |
| `ista`, the default | 15.5 GB | [IQ3_XXS by ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), for one card |
| `q4` | 24.7 GB | [UD-Q4_K_XL by Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), the most accurate, for two cards |
| `swift` | 15.5 GB | [UkisAI's fine-tune](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) that thinks for fewer tokens |
| `iq2s` | 13.4 GB | IQ2_S by ISTA-DASLab: smaller on the card, less accurate |

Other GGUF files do not work.

## Getting started

| you need | |
| --- | --- |
| card | a Tesla P100 with nothing else on it. Other cards do not work |
| system | 64-bit Linux with Python 3.9 or newer. Not Windows, WSL or macOS |
| driver | NVIDIA 525 to 580, with the proprietary kernel module |
| memory | 8 GB at least; about 46 GB free is fastest. A [12 GB card](https://github.com/JahadTK/Project-Neo/wiki/12-GB-cards) needs 12.6 GB more |
| drive | about 58 GB free, on an SSD |

```bash
git clone https://github.com/JahadTK/Project-Neo.git
cd Project-Neo
./neo setup
```

Setup asks a few questions, downloads the engine and the model, starts the server and tests it. It needs no compiler and no `sudo`, and goes on where it was if it is interrupted. Then:

```bash
./neo chat                       # a small chat in the terminal
```

or open `http://127.0.0.1:8094/` for the web page, or point a program at `http://127.0.0.1:8094/v1` (OpenAI) or `http://127.0.0.1:8094` (Anthropic).

More: [Installation](https://github.com/JahadTK/Project-Neo/wiki/Installation), [Building from source](https://github.com/JahadTK/Project-Neo/wiki/Building-From-Source)

## Everyday use

| command | |
| --- | --- |
| `./neo start`, `stop`, `restart` | the server. It does not start with the computer unless you turn on `./neo service on` |
| `./neo status` | what runs where |
| `./neo models` | the models: here, loaded, and their names for apps |
| `./neo get q4` | downloads another model, after asking |
| `./neo load q4 0+1` | loads a model: `0` on a card, `0,1` a copy on each, `0+1` on two that work as one |
| `./neo unload q4` | takes it off again |
| `./neo config` | shows the settings; `./neo config context 256K` changes one |
| `./neo bench` | measures your speed in about four minutes |
| `./neo doctor` | finds problems and says what to do |
| `./neo update` | gets the newest version; `--rollback` goes back |

More: [Everyday use](https://github.com/JahadTK/Project-Neo/wiki/Everyday-Use), [Configuration](https://github.com/JahadTK/Project-Neo/wiki/Configuration),
[Troubleshooting](https://github.com/JahadTK/Project-Neo/wiki/Troubleshooting), [what an update changes](https://github.com/JahadTK/Project-Neo/wiki/Installation#updating)

## Results

Tokens per second, one conversation, greedy, 64K context, on P100s at stock clocks and 175 W (1.3.0, 31 December 2026):

| | fresh text | code / doc edits | reading 39K tokens |
| --- | ---: | ---: | ---: |
| `q4`, two cards | 286 | 493 / 498 | 2,449 |
| `ista`, two cards | 202 | 387 / 402 | 2,389 |
| `ista`, one card | 136 | 268 / 277 | 1,132 |
| `iq2s`, one card | 134 | 259 / 268 | 1,134 |
| `q4`, one card | 78 | 122 / 128 | 579 |

Long contexts, several conversations, several cards, accuracy, and comparisons with other engines: [Performance](https://github.com/JahadTK/Project-Neo/wiki/Performance).
What is computed in which precision, and how it was checked: [Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics).

## Changing the code

A change or a port has to pass the full test, `tests/full_test.py`, which takes two cards for hours. It is not the benchmark, and using Neo does not need it: [Contributing](https://github.com/JahadTK/Project-Neo/wiki/Contributing).

## Credits and licence

Neo builds on [Qwen](https://huggingface.co/Qwen)'s model, the files of [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [Unsloth](https://huggingface.co/unsloth) and [UkisAI](https://huggingface.co/ukisai), and the formats of
[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), which it is checked against and borrows one header from. `bench.py` is from [Scream-P100](https://github.com/Megla123/Scream-P100). The name came from the r/P100Users community.
[All credits](https://github.com/JahadTK/Project-Neo/wiki/Credits-And-Licences)

MIT, see `LICENSE`. The ready-made engine contains NVIDIA's CUDA runtime under NVIDIA's terms (`release/NOTICE.txt`); third-party material is listed in `THIRD_PARTY.md`.
