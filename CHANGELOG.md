# Changes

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
