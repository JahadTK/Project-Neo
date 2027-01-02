# Changes

## 1.4.0 (2027-01-02)

**Faster on one card**

| tokens per second, one card, one conversation | 1.3.0 | 1.4.0 | |
| --- | ---: | ---: | ---: |
| `ista` (IQ3_XXS), fresh text | 136.2 | 174.9 | +28% |
| `swift` (IQ3_XXS), fresh text | 129.4 (1.2.0) | 174.4 | +35% |
| `iq2s` (IQ2_S), fresh text | 134.2 | 162.8 | +21% |
| `q4` (Q4_K_XL), fresh text | 77.6 | 125.3 | +61% |
| `q4`, editing a Python / a Markdown file | 122 / 128 | 172 / 177 | +41% / +38% |
| writing after a 39K-token prompt: `ista` / `iq2s` / `q4` | 104 / 115 / 64 | 132 / 145 / 103 | +27% / +26% / +61% |

- **Writing.** The steps of 1 to 4 tokens, in which text is written, take about half as many launches: the router, the recurrent layers' input and the attention's queries, keys and values go with the mixer in front of them, the recurrent core with
  its output matrix, all experts of a layer together. The dense matrices of the recurrent layers are multiplied in half precision pairs at 1 token too, as they were from 2 tokens on; **the experts stay in full precision**.
  Edits with the small files gain 1 to 3%; reading is as fast as before. Perplexity differs by at most 0.15% between reading and steps of 4, 12 and 16 tokens.
- **Q4_K_XL on one card**, whose experts are fetched from system memory as they are needed, computes them in one launch a layer, in full precision as before. They took 8 of 22 ms a step until now.
- **The next word** is looked for in a 2-bit copy of the output matrix first, and drafts come from the whole vocabulary, as on two cards since 1.3.0. That and the routers in 16 bits take 210 MB of the card; they are left out where the context would
  no longer fit whole beside them, or where fewer than 65,536 tokens of a longer one would stay on the card.
- **This is for one conversation at a time** (`slots` 1, the default). A card that is set up for several (`slots` 2 to 4) writes about as fast as with 1.3.0: 2% faster from fewer copies and waits between the processor and the card,
  by Imerryman ([#2](https://github.com/JahadTK/Project-Neo/pull/2)).

**Faster on two linked cards with the small files**

| fresh text, tokens per second, two cards | 1.3.0 | 1.4.0 | |
| --- | ---: | ---: | ---: |
| `ista` (IQ3_XXS) | 201.9 | 243.9 | +21% |
| `iq2s` (IQ2_S) | 196.1 | 232.1 | +18% |

- They now have the short steps that Q4_K_XL got in 1.3.0: one matrix in another format had kept them from it, and the experts, the recurrent layers and the attention have joined launches for their formats. Q4_K_XL on two cards is as fast as before.

**Tests**

- The full test measures the speed of one conversation alone too, and compares every speed with the last release's (`tests/speed_release.json`) on the same kind of card: more than 6% slower fails.
- The slot test no longer counts it as a fault when a conversation is rightly read again after an answer with half a character in it.

**What happens when you update**

- Stored conversations may be read again once. Nothing else to do.

## 1.3.0 (2026-12-31)

**Faster on two linked cards with Q4_K_XL**

| tokens per second | 1.2.1 | 1.3.0 | |
| --- | ---: | ---: | ---: |
| fresh text | 170.6 | 286.2 | +68% |
| editing a Python / a Markdown file | 364 / 392 | 493 / 498 | +36% / +27% |
| reading 39K tokens | 2,434 | 2,449 | +1% |
| writing after it | 137.0 | 215.5 | +57% |
| four conversations writing at once, together | 239 | 300 | +26% |
| writing at 900K tokens of context | 81 | 124 | +53% |

- **Writing.** The short steps of 1 to 8 tokens, in which text is written, are new: a layer takes 4 launches instead of about 20, each asks for its weights before it needs them, and the code of a layer stays within the 128 KB the card
  keeps at hand. The next word is looked for in a 2-bit copy of the output matrix first, with a proven bound; the draft layer proposes from the whole vocabulary and up to 7 words. Several conversations at once use the same steps.
- **Reading.** The two halves of a partial sum are added in half precision (`NEO_FP16_READ_PAIR=0` in the environment: as before). Perplexity on two texts, in pieces of 8K and 32K tokens, changes by 0.01 to 0.10%; another step size alone
  changes it by up to 0.2%. How much it brings depends on how warm the cards are: 2,374 and 2,524 tokens per second in two runs; one after the other in a program of its own, 2,440 without and 2,600 with it.
- IQ3_XXS and IQ2_S on two cards write fresh text at 202 and 196 instead of 175 and 176 tokens per second. On one card they gain 4 and 2%, and up to 6% in edits.
  The figures of 1.2.1 in the table are those measured with 1.2.0, whose arithmetic it shares.

**New**

- **`thinking_budget`** is a real limit: at so many tokens of reasoning the server closes it with a sentence that says so, and the model answers. Also as `thinking_budget_tokens`, in `chat_template_kwargs`, as OpenRouter's `reasoning.max_tokens` and as
  Anthropic's `budget_tokens`, which only chose a reasoning level before. A step writes several tokens, so it can be a few more.
- **`web_origins`**: web apps at other addresses that may use the model from your browser, for example `./neo config web_origins "https://app.example.com"`. Empty, the default: none. They never reach the settings, the log or the figures.
- **An agent that makes the same tool calls again and again** with the same results gets a note behind the third one that repeating them gives nothing new. The client's messages stay as they are. `loop_guard` off or report: no note.

**Fixed**

- **A tool call that the model writes before it has closed its reasoning is delivered.** It stayed in the reasoning before, the answer came out empty, and an agent stood still. A call that the reasoning goes on after is still only a thought.

**What happens when you update**

- Stored conversations are read again once, on every setup: what is stored with them has grown.
- A request with a `seed` gives another answer than with 1.2.1.

**For people who change Neo's code**

- `tests/full_test.py` compares every step size from 2 to 16 tokens with single tokens now, with the memory laid out as in use, and looks for loops and leaked tool calls (`server/tests/loops_live.py`).
  It also goes where a context does not fit the cards and older tokens are streamed. `--only` takes the names of single tests. It takes about three and a half hours on two P100s now.

## 1.2.1 (2026-12-26)

**Fixed**

- **Two linked cards that exchange everything through system memory read prompts more slowly than with 1.0.0** ([issue 1](https://github.com/JahadTK/Project-Neo/issues/1)). That is the way where the cards cannot write into each other's memory,
  most often because the IOMMU is on. Since 1.1.0 the receiving card waited for a part of each copy instead of computing meanwhile. Reading is 12% faster there now: 2,482 instead of 2,215 tokens per second with Q4_K_XL on two cards
  in x16 slots, as fast as direct copies. In slower slots the gain can differ.
- `tests/full_test.py` did not start with Python 3.9 to 3.11.

Nothing changes for one card, or for two that reach each other directly, and nothing in what is computed: stored conversations are continued.

## 1.2.0 (2026-12-26)

**Faster, on every setup**

| tokens per second | 1.1.0 | 1.2.0 | |
| --- | ---: | ---: | ---: |
| IQ3_XXS, one card: fresh text | 116.6 | 130.1 | +12% |
| IQ3_XXS, one card: editing a Python / a Markdown file | 197 / 208 | 253 / 276 | +29% / +33% |
| Q4_K_XL, two linked cards: reading 39K tokens | 2,240 | 2,432 | +9% |
| Q4_K_XL, two linked cards: fresh text | 166.6 | 170.3 | +2% |
| Q4_K_XL, two linked cards: editing a Python / a Markdown file | 350 / 376 | 365 / 392 | +4% |

Both versions were measured one after the other, nothing else running. More figures: [README](README.md#results).

- **Writing on one card.** Steps of several tokens, which drafting makes, now read each weight once for all their tokens, and the experts of a step are grouped. So what drafts well gains most: edits and code. IQ2_S, Swift, the
  12 GB card and several conversations at once gain in the same way.
- **Reading** is 9% faster with Q4_K_XL on two linked cards, and 2 to 4% on one card and with IQ3_XXS on two. With one conversation at a time, two linked cards read in steps of 7,168 tokens instead of 6,144 where the whole
  context fits on them (up to 169K with Q4_K_XL); longer contexts and several at once keep the old steps, and no context got shorter for it.

**What happens when you update**

- Stored conversations of models on one card are read again once, because some sums are added in another order. So are those of two linked cards that serve one conversation at a time. Others are continued. There is nothing to set.

**New**

- **The full test, for people who change Neo's code or port it to another card**: `tests/full_test.py`. One command runs every test there is on two cards, says loudly what failed, and writes a report that can be
  compared with one from the P100. **It is not the benchmark and not needed to use Neo**: it takes hours. `./neo test` checks an installation in seconds, `./neo bench` measures its speed in minutes.

**Fixed**

- When an update could not be tested because a program was using the card, the web page said that the new version did not pass its test. It now says that the test could not run, and why.
- Advanced, Conversations: the two times for deleting were hard to tell apart. They have a heading of their own now, "Delete automatically after" and "Delete button: only if unused for", and each says in words what it
  does as it is set; 0 means never for the one and all for the other.
- **Two of the longest contexts did not load** (IQ3_XXS and Swift on one 16 GB card): two conversations of 925K with a 16-bit index, and three of 1,017K. The longest are 903K and 991K. With `index_bits auto`,
  two conversations of more than 903K now take 8 bits by themselves, so a setting of 925K loads.
- After an update, "Reload the page" was still there when the page had been reloaded.

## 1.1.0 (2026-12-25)

**New**

- **A list of the conversations on the web page, to delete some or all of them.** Click "Parked" on the Monitor, or "Conversations" further down. Every conversation that no
  request is using is there, of all models: its name, whether it is on a card, in memory or on the drive, its tokens, its size and when it was last used. Choose some and delete them,
  or delete those that are unused. One that has gone on since the list was made is not deleted. The text of a conversation is not shown. Before, only
  "Delete all now" on the Advanced tab did this, for all of them at once.
- **What "unused" means is yours to say**: the new setting `conversations_unused` (Advanced, Conversations) is the time that nobody went on with a conversation before the "Delete unused"
  buttons take it, there and in the list. 0, the default, takes every one that no request is using, as before. `./neo forget` still deletes all of them.
- **Weeks, days, hours and minutes** for that time and for "Delete when unused for" (`conversations_days`), which took only days: `./neo config conversations_days "12 hours"`.
- **"Writing" and "Prompt reading" at the top of the Monitor keep the last total** when nothing runs, dimmed, with how long ago that was, as the tiles of the conversations do.
  Reading showed an average of the last minute before, and writing fell to 0. While something runs both show the total of now.

**Fixed**

- **Loading on two linked cards could go on forever** on computers where the cards cannot write into each other's memory, most often because the IOMMU is on (the usual setting on many
  AMD boards). The driver says that they can, and the data never arrives. Now the cards send each other test data at load; if it does not arrive, all that they exchange goes through system memory,
  and the log says so. That is slower, so switching the IOMMU off, or `iommu=pt` on the kernel's command line, is still worth it (see the wiki, Models). If the cards lose each other in another way, the load ends with an error after
  about a minute.
- **A P100 beside a much older card** (seen with a GTX 750) could not load a model: "the card sees pinned memory at another address". It works now.
- The Power window said that Neo's cards draw 0 W.
- `conversations_days` did not delete the stored conversations of models that are not loaded.

Nothing changes in how anything is computed: conversations stored by 1.0.0 are continued.

## 1.0.0 (2026-12-24)

**What to know before the update**

- Your settings are carried over and the old file is kept; `./neo update --rollback` puts it back.
- **Without an `alias` of your own, the model's name for apps changes** from `qwen4-35b-a3b` to `qwen4-35b-a3b-iq3_xxs` (or the name of the file you use). The old name
  goes on working: a name Neo does not know goes to the model that was loaded first.
- **`./neo load` takes the model's name first**: `./neo load ista 0,1` instead of `./neo load 0,1`. `./neo config variant`, `gpus` and `alias` are gone, and say what to type instead.
- Conversations stored on the drive are read again once.
- An app that sent a setting Neo does not support gets an error now instead of an answer without it.
- If you use the Hardware tab, run `sudo ./neo hardware enable` once.

**New**

- **Load any model on any card, or on two linked cards, side by side behind one address.** On the web page's Monitor, pick the model and the
  card or cards; two cards that work as one are drawn linked. In a terminal:

  | | |
  | --- | --- |
  | `./neo load ista 0` | the model on card 0 |
  | `./neo load q4 1+2` | the larger one on cards 1 and 2 as one, beside it |
  | `./neo load ista 0,1` | a copy on each card |
  | `./neo load q4 0+1 --switch` | what is in the way is unloaded first |
  | `./neo unload q4`, `./neo unload ista 1` | take it off; take off only the copy on card 1 |
  | `./neo models`, `./neo get q4` | see all of them; download one |

  Without cards named, Neo picks free ones that fit. What is loaded comes back at the next start. Every model runs in a process of its own, so a fault in
  one leaves the others running.
- **A larger model for two P100s: `q4`** (Unsloth's UD-Q4_K_XL, 24.7 GB, with its own n-gram table of 11.5 GB). Each card holds half of it and both work on
  every token. It has everything the others have: up to four conversations at once, contexts to 1M (896K each with four at 16 bits), stored conversations and
  images. Two cards need 16 GB each. It also runs on one 16 GB card, with a part of its experts in 23 GB of system memory:
  under half the writing speed and a quarter of the reading speed. On two cards it writes 168 tokens a second (fresh text) and 349 to 375 in edits, and reads 2,239;
  two linked cards make the other files faster too: 1.4 times in writing fresh text, 1.7 times in edits and twice in reading, nearly as fast as `q4` there.
- **Each model and quant has its own name for apps**: `qwen4-35b-a3b-iq3_xxs`, `swift-qwen4-35b-a3b-iq3_xxs`, `qwen4-35b-a3b-iq2_s` and `qwen4-35b-a3b-q4_k_xl`.
  `/v1/models` lists every model that is on this computer, the loaded ones first, each with its own context, images, tools and reasoning levels, and a `status`
  that says whether it is loaded; so an app can be set up for all of them once. A model that is not loaded gives a clear error and is never
  answered by another one; a name Neo does not know goes to the model that was loaded first. **If you had set `alias`, that name stays.**
- **The IQ2_S model file: `./neo get iq2s`, then `./neo load iq2s`** (13.4 GB, from the same repository). 2.1 GB smaller on the card, so longer
  contexts fit (four conversations of 1M at 16 bits, two at 32), at a cost in accuracy: perplexity 1 to 3% higher than the default file.
  It holds IQ1_S matrices, which earlier versions refused ("unsupported type 19"); they are loaded as IQ1_M, the same values to the bit.
  A file with a type Neo does not read now says which type and in which tensor.
- **The 12 GB P100 works.** It cannot hold the whole model, so the experts used last stay on the card (about 180 of each layer's 256 with one
  conversation) and the others are fetched from system memory when a token needs them. The answers are the same to the last bit. Setup, `./neo doctor`,
  `load`, loading on request and the web page accept the card; there is nothing to set, and it can be used beside 16 GB cards. It needs 12.6 GB of
  system memory that stay reserved, once for all cards; a start without them says so. The contexts are 1M with one to three conversations at once and
  760K with four. On a 16 GB card held to 12 GB, writing was 6% slower than with all 16 (11% when the
  topic changes with every answer, 15% with four conversations) and reading as fast; the real card's own memory is also a quarter slower, which we could not measure. Nothing changes on 16 GB cards: with the whole model on the card the same code runs as before.
- **Longer contexts with several conversations on a card: 1M each with two, 1,017K with three, 669K with four** (before: 467K, 283K
  and 187K). With long contexts the model searches an index of the whole conversation at every token, so that index has to stay on
  the card, and it was what limited the slots. The new setting `index_bits` (Context index on the web page) says how precisely it is
  kept: `32` bits a number as before, `16` or `8`. It raises or lowers the longest context, depending on the slots:

  | Conversations at once | 32 bits | 16 bits | 8 bits |
  | ---: | ---: | ---: | ---: |
  | 1 | 1M | 1M | 1M |
  | 2 | 467K | 925K | 1M |
  | 3 | 283K | 549K | 1,017K |
  | 4 | 187K | 361K | 669K |

  **`auto`, the default, takes 16 bits, or 8 where 16 do not fit.** Only the index is rounded, never the text the model reads: in our
  recall tests 16 and 8 bits did as well as 32 (the wiki has the figures). Writing is as fast. Reading is too, and near the limit of
  32 bits faster, because more of the card is left for it: with three conversations of 256K, 1,060 instead of 750 tokens a second.
  `./neo status`, the log and the web page say which precision runs. **After the update, conversations stored on the drive are read
  again once**, and long answers can differ from 0.11.0's in places. `./neo config index_bits 32` keeps everything as it was, to the last bit.
- **The web page's context list goes by the memory that is free**, on the chosen cards and in the computer. Sizes that cannot start are grey
  and say why: the index setting or the number of conversations that would make them fit, another program on a card, or the system
  memory needed. The list follows the cards, the slots and the index as they are changed.
- **System memory is counted for all cards together.** Three cards with two conversations of 1M each can come to 78 GB. `./neo config` and
  `./neo start` and the web page say so when full conversations would need more than is free, or when the n-gram table would then no longer fit beside
  them (it is partly read from the drive then: slower writing, the same answers). They only warn: conversations that never get that long are fine.
- **Settings of one model: `./neo config q4.context 256K`**, and the same for `slots`, `index_bits`, `cards`, `alias` and `model`. Without one, the
  general setting counts. **Your `neo.conf` is carried over**: `variant`, `gpus`, `model` and `alias` become settings of the model you had. The old file is kept, and
  `./neo update --rollback` puts it back. Conversations stored on the drive move to a folder of their model;
  `conversations_disk` is the space for all models together.
- **A request can load its model: `./neo config load_on_request last`** (Load when a request comes, on the web page; off by default).
  A request for a model that is not loaded loads it and waits, usually 10 to 60 seconds, longer for `q4`; others that come meanwhile wait for the same
  load, and streams get their signs of life. `last` takes the cards that model had last, `first` the first free ones that fit. A request never takes a card from
  another model or another program. Nothing else loads it: not the start, status, `/v1/models`, token counting or the web page. If no
  card is free or the load fails, requests get an error that says why, and a failed load is not tried again for half a minute. **After `./neo
  unload` or Unload on the page, requests load nothing** until the model is loaded by hand again (or the server restarts): whoever unloads it wants the card.
  **`after_unload`** (After unloading by hand, on the page) changes that: `wait`, the default, is that rule; `load` lets the next request load it again, as after
  `idle_unload`. The error requests get, `./neo status` and the page say which it is and how to change it.
- **A model can go off its cards when nobody uses it: `./neo config idle_unload 30`** (Unload when idle after, on the web page, where it
  applies at once). After that many minutes without a request to it, a model is taken off its cards, so that other programs can use
  them; the server goes on. 0, the default, is never. Status, metrics and the web page do not count as requests, an answer
  that takes longer than the limit is finished, and a request that comes as the model goes gets the error "No model is loaded" with the reason, never
  half an answer. Conversations are kept as with `./neo unload`: 2,048 tokens or more on the drive if `conversations_disk` is on,
  otherwise they are read again. This works with `load_at_start = on` too.
- The Monitor shows the highest writing and reading speed so far, of all cards together. It is kept across restarts.
- **Updating from the web page**: "Check for updates" now has an "Update" button. It does what `./neo update` does: the new version is downloaded while the
  server goes on, answers in progress are finished, the new version is tested on your card, and it replaces the old one only if that went well. The page shows
  the steps, and "Go back" undoes the last update.
- **Stored conversations can be deleted: `./neo forget`**, or "Delete conversations…" on the web page (Advanced, Conversations). It says how many
  there are and asks first (`--yes` does not), and deletes those in memory, on the cards and on the drive, and the responses kept
  for `previous_response_id`. One that a request is using stays. It works with the model loaded, unloaded, or the server stopped.
  **`conversations_days`** deletes conversations by itself that were not used for so many days (0, the default: never).
- **A small n-gram table: `./neo config ngram_table small`** (21.8 GB instead of 41; `./neo setup --ngram-table small`). The same
  table as released, rounded to 8 bits a number (Q8_0, from the same repository): its rows are 0.5% off, and in our tests answers were as
  good (perplexity on code and documentation within 0.1%). It fits in the memory of computers that would read the full one from the
  drive; setup asks there. The full table stays the default. Conversations stored with the other table are read again.
- **`presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` work** in chat completions, `/v1/completions` and the
  Responses API; until now they were ignored without a word. They count the answer's tokens, the repetition penalty also the prompt's.
  Control tokens (the ends of reasoning, of a call or of the answer) get no penalty, so tool calls and JSON stay whole. A request without them
  runs exactly as before.
- **`./neo report`** writes one text file for a bug report: the check of `./neo doctor`, the settings, the running server, the cards'
  error messages and the log of this start and the one before. It sends nothing. Names, paths, addresses, keys and conversation text
  are left out: requests are only counted, and the log keeps only words that Neo's own source contains.
- **`./neo bench`** measures the running server in about four minutes: writing, reading 4K, 16K and 48K tokens, and several
  conversations at once. The texts are the same for everybody and answers have a fixed length, so results can be compared; it prints a table to share.
- The Monitor's prompt reading speed is the total of all cards, models and conversations, as the writing speed is. Before, it was the average of the prompts read.
- `GET /health` also names the loaded models and those that failed, with the reason; `/metrics` has `neo_model_ready` for each model, and the model on each card's figures.
- **`NEO_TEST_VRAM=MiB`** (tests): the engine and setup behave as if each card had only so much memory, in every size decision; a list
  (`0,12190`) is one for each card. `12190` stands for the 12 GB P100. **`engine/tools/p100_check`** measures a card and its computer without a
  model: the memory a program gets, its speed, the computer's memory speed and latency, the PCIe link and its speed both ways, also while the
  processor reads memory, and the expert kernels on made-up weights.
- **Several cards share the token embedding too.** With the n-gram table on the drive, each card kept 1 GB of its own in system memory. Now everything
  but a card's small working buffers is there once, whatever the number of cards.
- **A conversation's next turn no longer rereads the last answer** when the model wrote a word in unusual tokens. It cost the length of the answer,
  in about one of ten turns; the answers were right.
- **Settings that change an answer and are not supported are refused**, with their name and what to use instead (`typical_p`, `mirostat`, `best_of`,
  `suffix`, `functions`, `guided_json` and others). Their neutral values, hints and labels such as `user` or `metadata`, and fields Neo does
  not know are accepted as before. **An app that sent such a setting got an answer without it until now, and gets an error from 1.0.0 on.**
- **Security: a review of the server, the web page, setup and the hardware helper.** Nothing changes for apps, `./neo` or the web page in
  normal use.
  - Without an API key, web pages of other sites could change settings through the browser of someone who has Neo running. They no longer
    can. One case needs a step: a server without a key that is opened **under a domain name of its own** (behind a proxy, say) shows its
    settings and figures only after `./neo config extra_args '--allowed-host neo.example.com'`, or with a key. Addresses, names without a dot
    and names such as `neo.local`, `neo.lan` or Tailscale's go on as before, and so do all apps.
  - The hardware helper refuses web pages too. **If you use it, run `sudo ./neo hardware enable` once after the update**: the helper is a copy
    that `./neo update` does not replace.
  - `image_fetch` never fetches from the server's own computer (127.0.0.1 and the like), and an image may take a minute at most.
  - Requests, grammars and schemas made to be deep, long or slow end with an error; some of them ended or stalled the whole server. At most 512
    connections at once, 128 from one other computer.
  - The chat template that comes with a model file runs in a sandbox, and sizes in model files and stored conversations are checked before use.
  - A key set on the web page is not visible in the computer's process list any more; the page cannot set `--lib`; other sites cannot show the page in a frame.
  - `./neo forget` also drops the text of recent tool calls, which the server kept in memory.

**Fixed**

- With two Project Neo folders on one computer, `./neo start` in the second used the first one's service, and `./neo service on` replaced
  it. A folder now leaves another one's service alone and says so.
- At its start the server deleted unfinished files in the conversations folder by a loose rule, so a file of yours called for example
  `neo-notes.dat` or `neo-x.tmp` in a folder you chose would have gone too. Now only files with exactly Neo's own names count, and links are never followed.
- A prompt as long as the one before it could show a reading speed of millions of tokens a second for a moment.

## 0.11.1 (2026-12-22)

- **Images are encoded on the card: about 0.6 seconds for a photo**, against 6 to 7 on a processor with AVX2 or AVX-512 and more than two minutes on
  one without. It takes no VRAM: the encoder's layers pass one after the other through the memory in which prompts are read. Its weights are in
  system memory once, whatever the number of cards, and 1.8 GB less of it than before. The card's other conversations wait that
  long; `./neo config image_encoder processor` encodes on the processor as before.
  `image_encoder` ("Pictures are encoded on", Advanced, Images) applies at once on the web page.
- A projector file whose sizes do not fit together is refused with the tensor's name.

## 0.11.0 (2026-12-21)

- **The server can start with no model loaded.** With `./neo config load_at_start off`, `./neo start` and the service start the
  server with nothing on the cards: it listens on its address, serves the web page, and answers every API with HTTP 503 and
  "No model is loaded: load it on the web page or with ./neo load" (in OpenAI's error shape, and Anthropic's for `/v1/messages`).
  `/health` says `"status": "empty"`, `"loaded": false`; `/v1/models` still lists the model's name. Nothing loads by itself: not
  a request, not a health check, not a visit to the page. So the service can start at boot and keep the cards free until the
  model is wanted.
- **`./neo load [CARDS]`** loads the model in the running server, on the cards of the `gpus` setting or the ones given, and waits
  until they serve. On the web page every free P100 has its Load button in this state. **`./neo unload`** takes the model off every
  card (an answer in progress is finished first) and frees their memory; the server goes on with none. Only a server started
  with `load_at_start = off` can be left with no card; one started with the model keeps at least one, as before. With storing on
  the drive on (`conversations_disk`), conversations of 2,048 tokens or more continue after the next load; without it they are
  read again.
- `./neo status` says "no model loaded". With `load_at_start = on`, the default, nothing changes.
- **An "Unload the model" button on every loaded card of the web page**, where a free card has "Load the model here". Until now
  it was only in the card's pop-up. It asks on the card itself, with Unload and Cancel in the button's place, and says where the
  card's conversations go. It is shown when the model may be taken off: with two cards or more, or on a server started with
  `load_at_start = off`.
- **The model list says what the model can do.** `GET /v1/models` now has the fields of OpenRouter's list (context length,
  pictures, supported parameters, reasoning levels), so programs that read them find the reasoning levels, tools and image
  input by themselves. In Anthropic's shape the model has its `capabilities`. The fields it had are unchanged.
- **OpenRouter's reasoning switches work** in chat completions: `reasoning: {"effort": ...}`, `{"enabled": false}` and
  `{"exclude": true}`, and `include_reasoning: false`. Until now they were ignored. `reasoning_effort` goes first.
- **Any context size on the web page.** The list also has the most that fits with 2, 3 and 4 slots (467K, 283K and 187K), and
  "custom" takes a size in K. `./neo config context` took such sizes already.
- **A restart checks the new settings first**, from `./neo restart` and from the web page: files, engine and images. If they
  cannot start, the running server stays up and the reason is shown; until now the old server was already gone by then.
  `./neo restart --check` only checks.
- With images on, the projector is also found beside the other variant's model, when the two share one n-gram table.
- The server's log no longer fills with the web page's own requests: its figures, log and hardware state, `/metrics` and
  `/health` are logged only when they fail.
- Web page: the memory and drive space for parked conversations have their unit (GB); reloading the page stays on the open tab.
- The engine's code is the one of 0.10.2: the same speed, the same answers, and conversations stored by 0.10.x are continued.

## 0.10.2 (2026-12-17)

- **Writing is about 18% faster at the model's own sampling settings** (temperature 1.0, top-p 0.95, top-k 20, Neo's
  defaults): 97.9 to 115.5 tokens/s with reasoning off, 89.9 to 105.6 with reasoning on, on one card, the mean of three runs.
  Every kind of text gains: prose 79 to 93, chat 87 to 106, other languages 78 to 95, code 109 to 129, JSON 98 to 120. Greedy
  answers (temperature 0) gain about 5.5%, and two or four conversations on a card about 9% together. On three cards, three
  conversations write 307 tokens/s together at the model's sampling settings (262 with 0.10.1) and 342 greedy (323). Two
  changes, about equal:
  - **sampling with top-k or top-p** looked for its cut over the whole 248K-token row many times in each step, about 3 ms of a
    15 to 20 ms step. It now looks over a short list of the tokens near the top and finds the same cut, so the tokens drawn are
    the same, to the last bit;
  - **drafting.** A guess from earlier text of the conversation is used only from 10 matching tokens on (it was 3: on short
    matches it was right half as often as the model's own MTP drafts), and each MTP draft goes into the window only while its
    chance of being accepted pays for the extra column. Of the drafted tokens 81% are now accepted, against 71%.
- **A greedy or seeded answer can differ from 0.10.1's in places.** Every token is still the model's own choice, and the
  window's length never depends on a random draw. But other tokens are now checked together in a draft window, and windows
  add up their sums in another order, partly in half precision, so at a near tie another word can come out. Of 28 test
  answers, 24 differ somewhere; 0.10.1 itself differs in 23 of them from its own answers with drafting off. With 0.10.1's
  windows all 28 are the same as before. Both versions get all 30 of the known-answer tasks right, and 1,800 sampled answers
  of each are alike as a whole.
- The one loss: a long code edit at temperature 0 is 1.5% slower.
- `NEO_DRAFT_ODDS=0 NEO_DRAFT_MATCH=3` gives 0.10.1's drafting back.
- The help for `draft_lookup` said it drafts from the n-gram table; it drafts from earlier text of the same conversation.
- `bench/draft_kinds.py` measures writing speed by kind of text and sampling settings; `bench/draft_sim.py` replays drafting
  choices on recorded steps.

## 0.10.1 (2026-12-16)

- **The web page shows every conversation of a card.** A card's box is divided into one tile for each conversation slot, like the
  cores of a processor: writing and reading speed (what the slot does not do now is dimmed and as it was last), a graph, how full
  the context is or how far the prompt is read, and the time it still needs. The box has the same size with one to four slots.
- Up to four cards stand in one row, more in rows of three or four; a first row with fewer cards is stretched to the full width.
- Cards that Neo does not use have a box of the same size, with their load, power, memory and clock. While the server starts, the
  cards it loads say so; until now they were shown as free, with a button to load the model.
- The page counts conversations, not cards: "3 writing, 1 reading". Until now a card that served several counted once. The
  card's line adds the reading speed, and with several slots the `balance` and `prompt_order` in use.
- `bench/charts/v0100_charts.py` draws two charts for the wiki: one to four conversations writing on one card, and reading and
  writing at the same time at each `balance`, now measured for every mix of two, three and four.
- The engine is the one of 0.10.0; conversations stored by it are continued.

## 0.10.0 (2026-12-16)

- **Several conversations at once on one card** (`./neo config slots 2`, up to 4; off by default: with `slots = 1` nothing
  changes). Nobody waits for a free card any more; the conversations share its speed instead:
  - conversations that write together share the steps of the model, so the card writes more in total than it does for one:
    about 20% more work in the same time with two, 25% with three and 29% with four. Each gets the same number of
    steps, so one whose drafts are accepted more often writes more tokens per second;
  - **a long prompt no longer stops the others.** It is read in the same 2,048-token parts as before, and between the 40
    layers of each part the writing conversations get their steps. `balance` says how much of the card's time they keep:
    next to a 60K-token prompt, a conversation goes on at 76, 46 or 20 tokens/s (`writing`, `balanced`, `reading`; 107
    alone) while the prompt is read at 426, 656 or 865 (1041 alone);
  - when several prompts wait, `prompt_order` says whose part is next: `shortest` (the least left to read), `turns` or
    `order`. Changed on the web page, both settings take effect at once;
  - **no answer changes.** A conversation's steps are computed as if it were alone: the same tokens and the same
    log-probabilities, to the last bit, next to any others, in every order and balance;
  - two people chatting on one card finish in 44 seconds what took 61 one after the other, and a short question is answered
    after 0.2 to 1.3 seconds instead of 1 to 9. Two coding agents gain less, 302 seconds instead of 330: their edits are already
    written many tokens at a time, in steps that are not shared;
  - the same request sent several times at once (several samples of one prompt, parallel agents) runs side by side, and its
    prompt is read once;
  - each slot has the whole context, so a long one fits fewer times: of the sizes offered, two or three fit
    with up to 256K and four with 128K. What does not fit is refused when it is set.
- **OpenAI's Responses API** (`POST /v1/responses`), next to chat completions and Anthropic's Messages API. Codex CLI, the
  OpenAI SDKs' `responses.create`, `.parse` and `.stream`, OpenAI's Agents SDK and the Vercel AI SDK work with it as they are:
  - the whole event stream, function tools (strict ones too), tools in namespaces, every form of `tool_choice`, JSON
    schemas, images (also ones a tool returns), log-probabilities, `input_tokens`, `truncation`;
  - **custom tools with a grammar.** The input of a `custom` tool is held to its Lark grammar or regular expression while it is
    written, so Codex's `apply_patch` gets a patch it can read;
  - **reasoning goes back as it came.** The model's reasoning is in the reasoning item's `content`, and with
    `include: ["reasoning.encrypted_content"]` also in that field, in base64 (not encrypted: there is nobody to hide it from). Sent
    back, it keeps the prompt's tokens the same, so in a Codex session each turn reads only what is new;
  - **`previous_response_id` works from memory only:** up to 64 MB of recent responses (`./neo config responses_mb`, 0 keeps
    none), never on the drive, and nothing of a request with `store: false`;
  - what Neo cannot do is said, not skipped: background mode, stored conversations, files, and the tools OpenAI runs get an error
    that names them. Only web search, image generation and OpenAI's tool search, which Codex offers by default, are left out when
    the request has other tools; the model is not told of them, and the response does not list them.
- **Anthropic's Messages API: Claude Code and the current SDKs work.** The requests of Claude Code 2.1 and of Anthropic's Python
  and Node SDKs were recorded and compared with the API's documentation:
  - **Fixed: Claude Code could not start.** It sends its environment in a system message between the others, which was
    refused. Such messages now stay in their place; `clear_at` and an effort set there are followed;
  - **Fixed: a full context ended the session.** The error now says "prompt is too long: N tokens > M maximum", the words at which
    Claude Code and others compact the conversation and go on;
  - **Fixed: the SDKs' tool runners lost the conversation after the first tool call,** because the server ignored that they asked it
    to keep it. It now says that it does not, with the code at which they send everything;
  - tools that a tool search finds (`defer_loading`, `tool_reference`), and tools added or taken away in between, are shown to the model
    where they come in, so the prompt before them is not read again;
  - `thinking.display: "omitted"` gives an empty block whose signature carries the reasoning, so the model has it again in the next turn;
  - in a Claude Code session of 22 turns with edits, a request read 55 new tokens (median) and reused 99% of its prompt;
  - what would silently have done something else is refused: a last message of the assistant's (prefill), `mcp_servers`, `thread`, skills.
    Documents of plain text and search results are read; PDFs are still refused. `max_tokens: 0` only reads the prompt.
- **Changed: without a `thinking` field, the Messages API does not reason.** Until now the model reasoned at the server's default effort
  and the answer did not show it, so a client that had turned thinking off waited for it all the same. To have it: send
  `thinking: {"type": "adaptive"}`, or `"enabled"` with a budget. `output_config.effort` alone does not turn it on. The OpenAI APIs are
  as before: without `reasoning_effort` the server's default applies.
- **Fixed: stopping the server while a long answer was written ended in a crash,** and with several cards the conversations of the others
  were lost. An answer that runs past `stop_grace` is now cut off after its current step, its client gets an error that says so,
  and then every conversation is stored. "Restart now" on the web page cuts the answers off at once, as it says. The systemd service
  gives the server the time that takes (it had 20 seconds). In every version with storage.
- **Fixed: `./neo status` could end the server** when it ran on another card than card 0 and card 0 was full, and showed card 0's
  free memory. Since 0.5.0.
- **Fixed: a client that stopped reading its answer held the card,** for minutes, and everybody else with it; a paused terminal was enough.
- **Fixed: the beginning of a stop string was part of the answer** when the stop string was longer than one token: with
  `stop: "\nObservation:"` the answer ended in "Observation". In every version, in all APIs.
- **Fixed: strict tools let a text parameter be shorter or longer than its `minLength` and `maxLength`,** or outside an enum that the
  schema refers to (`$ref`, as pydantic writes it). Both are held now, lengths up to 1,000 characters. What a strict tool asks for
  beyond that is named once in the server's log.
- **Fixed, smaller:** a card taken off while the web page read its figures, or two cards taken off at once, could end the server; a wrong
  API key with a long conversation gave a broken pipe instead of a 401; `max_tokens: 0` meant no limit and is refused in the OpenAI
  APIs; fields of the wrong type gave a 500; `GET /v1/models/NAME` did not exist; the model list now gives the context's length.
- **Fixed: with several cards, agents that share a system prompt and tools waited for each other while a card was free.** The
  server told conversations apart by the first 512 tokens after a long system prompt, or of the whole prompt, so different
  conversations that begin with the same tools looked like one, which is served in order on one card. It now goes by all the
  tokens. Two such agents on two cards, with prompts of 5,000 tokens and answers of 300: the second's first token came after 4.7
  seconds instead of 12, and in later turns after 0.1 to 0.5 instead of 1.6 to 8. One card was never affected. The same request sent
  twice, or a follow-up sent before the answer is finished, waits for the card that has the conversation only while that is likely
  to be quicker than reading the prompt on a free one. In every version since 0.5.0.
- **The names from before 0.8.0 are gone,** as 0.8.0 announced: `SOLO_*` switches are no longer read (set `NEO_*`), and
  `libsolo_api.so`, `solo_cli` and `server/solo_server.py` no longer exist. The server writes one line in its log for each
  `SOLO_*` switch that is still set, so none stops working unnoticed.
- **The engine library's C functions are called `neo_*`** (`neo_open`, `neo_prefill`, ...; `solo_*` before). Only a program
  that loads `libneo.so` itself has to change; the server and setup are changed with it. Nothing in the engine's
  arithmetic changed, and conversations stored by 0.9.0 are continued.
- **Fixed: strict tools and JSON schemas with limits on whole numbers were refused,** among them every schema zod 4 writes for
  `z.int()`, which holds the smallest and largest safe integer. `minimum`, `maximum`, `exclusiveMinimum` and
  `exclusiveMaximum` are now enforced for `type: "integer"`: the model cannot write a number outside them. For `type: "number"` they
  are still refused with a message that says so.
- **Fixed: a restart from the web page lost the conversations it said it kept.** The page stops new requests first, and the
  server took that for a second order to stop and ended before storing anything, so every conversation was read again
  afterwards. `./neo restart` was not affected.
- **Fixed: `return_progress` broke the stream it was asked for.** An error in the thread that watches a stream ended that
  thread, so no progress was reported, no sign of life was sent during a long read, and a client that left was not noticed
  until the answer began. In every version since 0.5.0.
- **Fixed: a wrong first token when a prompt ends exactly where a set-aside conversation stands.** The state kept for that
  conversation held the logits of another position. It takes a raw completion (`/v1/completions`) that the model ended by itself,
  another conversation in between, and then the first one's prompt and answer sent back as they are. Chats, a repeated
  prompt, "regenerate" and a retry after a lost connection were not affected, since their prompts end elsewhere or at
  a point whose logits are right.
  One case remains: a conversation that 0.9.0 or earlier set aside, continued and then stored on the drive, if its raw text is sent back
  ending exactly at the point where it was set aside. Nothing marks that point in the old file; it is right again once the
  conversation has been read anew.

## 0.9.0 (2026-12-16)

- **Prompts are read faster, with the same results bit for bit.** On one card, prompts of 4K / 15K / 64K tokens are
  read at 1033 / 1046 / 1052 tokens/s instead of 897 / 896 / 894 (+15.1 / +16.7 / +17.6%) (four runs each,
  alternating). What is new, each behind a switch whose `0` runs 0.8.0's kernel:
  - the prompt GEMMs run in a new kernel, `k_gemmC` (`NEO_GN_C` for the lane-sliced dense matrices, `NEO_GN_CQ` for the
    Q8_0 ones, `NEO_GN_CE` for the experts, whose tiles are now 64 tokens wide). The earlier kernel was held up by the
    number of instructions it issued, not by waiting, so the new one decodes weights with fewer of them and loads them
    where the compiler does not stall on them. Most matrices take 8 to 17% less time;
  - the fp16 form of the activations is made once when two matrices read the same ones (`NEO_XH_REUSE`), and for the hc
    mixers in the norm before them (`NEO_HC_NORM_PREP`);
  - sparse prompt attention runs in `k_qsa_attend_c` (`NEO_ATTN_C`), in about 40% less time;
  - the GDN's convolution and delta rule ask for their inputs ahead of use (`NEO_GDN_CONV8`, `NEO_GDN_AHEAD`).
- **The same bits, checked:** the kernels' outputs on the model's real weights (2.5 billion values over 16 chunk
  lengths), the prompt logits and greedy text of 0.8.0 and 0.9.0 at eight chunk sizes from 100 to 4,096 tokens with K/V
  streaming on and off, the 28 golden answers, answers about images, and the arithmetic probe, which is unchanged, so
  **conversations stored by 0.8.0 are continued by 0.9.0.**
- **Fixed: a conversation restored from the drive could go on slightly differently** from one that never left memory.
  When it had ended inside a block of 4 tokens (three lengths in four), the engine gave that one block's index key the
  position 0 instead of its own, because its table of positions held only the cells it had read itself since it
  started. The K/V rows and the recurrent state were right, and the effect was small (a few words of a long answer, if
  any), but it was not what the documentation promises. In every version since 0.6.0. The same could happen when a
  conversation moved to another card. A wrong key that an earlier version stored stays until that conversation is read
  again. `engine/tests/test_restore.cu` now compares rows, keys, state and logits byte for byte between a process that
  read the conversation and one that did not.
- **Fixed: a 1M context starts again.** 0.8.0 as released could not start with `context = 1M`: its last kernels took
  the megabyte that size had left, and the server stopped with "not enough VRAM for a context of 1048576 tokens"
  (checked with the published engine file on three cards; 768K starts there). 0.9.0 keeps 120 MiB of VRAM in reserve
  instead of 150 when a context does not fit otherwise, and leaves every other size as it was. Tested on three cards
  with images on: a prompt of 992,966 tokens read in 31 to 34 minutes with all four codes hidden in it found, code
  edits, log-probabilities, constrained output, and that conversation set aside, taken up again, and restored from the
  drive after a restart. Never less than 92 MiB of VRAM stayed free. The release's clean-image test now starts the
  packed engine at every context size setup offers. On 0.8.0, `./neo config context 1047552` starts.
- **Speed, the rest** (four runs each, 0.8.0 and 0.9.0 alternating, a fresh server per run, clocks logged): unchanged
  within noise. Decode of fresh text (`bench.py`) 109.2 and 109.2 tokens/s, after a 16.9K-token prompt 110.0 and 109.8,
  after a 60K-token prompt 134.4 and 134.3 (ten runs each), drafting tasks 119.6 and 119.7 at the start of the context
  and 104.9 and 104.8 at ~15K tokens, a code edit 182.6 and 182.9 at temperature 1.0 and 200.9 and 201.1 greedy.
  Several cards (`bench/cards.py`, two runs each, alternating): three conversations on three cards decode at 108.6
  tokens/s each and 325.0 summed on 300-token answers (0.8.0: 108.1 and 323.7), 99.0 and 297.0 on 2,048-token answers
  (0.8.0: 97.9 and 293.7). Three cards reading a fresh 60K-token prompt each at once read 1045 tokens/s each and 3135
  together (0.8.0: 889 and 2668).
- **Prompts read in smaller chunks gain too:** a 15K-token prompt reads at 761 tokens/s in chunks of 512 tokens and 986
  in chunks of 1,024 (the `batch` setting; 0.8.0: 693 and 858; two runs each, the card at 80 °C).
- The GitHub tests use the current versions of `actions/checkout` (v7), `actions/setup-python` (v7) and `actions/cache`
  (v6), which run on Node 24.
- New benches: `engine/tests/bench_gc.cu` and `bench_attn.cu` compare the new kernels with the ones they replace,
  output by output, and time both. `bench/charts/v090_charts.py` draws the README's images.

## 0.8.0 (2026-12-15)

- **The names: `SOLO_*` switches are `NEO_*`,** and the files with them: `libsolo_api.so` is `libneo.so`, `solo_cli` is
  `neo_cli`, `server/solo_server.py` is `server/neo_server.py`; log lines start with `neo:`, and `/v1/models` says
  `owned_by: "project-neo"`. Every switch keeps the rest of its name (`SOLO_PARK_GB` -> `NEO_PARK_GB`). **The old names
  still work in 0.8 and 0.9** and are dropped in 0.10.0: a `SOLO_X` that is set counts as `NEO_X` (`NEO_X` wins if both
  are set), with one line in the log for each; `server/solo_server.py` starts `neo_server.py`; the build makes a
  `solo_cli` copy and a `libsolo_api.so` link, and the release file carries the link; setup and `server/run.sh` count a
  `SOLO_X` from the environment before their own defaults. The C API keeps its function names
  (`solo_open`, ...). The fingerprint of stored conversations reads the engine's `NEO_*` switches and leaves out setup's and
  the server's own (`NEO_MODEL`, `NEO_API_KEY`, ...) and any name that looks like a secret, since it is written next to
  the conversations in plain text; `server/tests/test_env_names.py` keeps that list complete. See
  [Configuration](https://github.com/JahadTK/Project-Neo/wiki/Configuration#the-names-since-080).
- **Drafting windows of 9 to 16 tokens are faster:** their hc chain runs in the persistent fp32 kernel that windows of 1
  to 8 already used (`NEO_HC_TAIL_MAX`, 16; 0.7.0: 8), and a window of 9 takes its 9 columns in one pass of `k_ls_mvs`
  (`NEO_MVS_9`). A step of 9 tokens takes 43.3 ms instead of 50.3, 12 tokens 52.6 instead of 58.9, 16 tokens 71.4
  instead of 74.9 (at depth 1K); windows of up to 8 and single-token decode are unchanged. Code edits, which draft long
  windows, gain the most (see Speed below), with the same text as under 0.7.0's settings.
  It is a numeric change, taken after gates (path_kl, every window deferred, against one token at a time; 0.7.0's
  settings -> 0.8.0's): Vim's `version9.txt`, 16 chunks of 512, perplexity 5.1407 -> 5.1419 in windows of 9, 5.1652 ->
  5.1467 in windows of 12, 5.1651 -> 5.1461 (13), 5.1476 -> 5.1503 (14), 5.1570 -> 5.1408 (15); in windows of 12 the
  mean KL went from 1.11e-2 to 1.23e-2 with the 99th percentile from 0.160 to 0.128 and top-1 from 96.45 to 96.72%, and
  **one token reached KL 6.1** (deterministic; 0.7.0's largest there was 0.79). The ggml-cuda source: 2.7812 -> 2.7785
  (12), 2.7776 -> 2.7804 (16). Full texts: Vim 3.3826 -> 3.3844 (12) and 3.3816 -> 3.3849 (16), one token at a time
  3.3832; ggml-cuda 2.1973 -> 2.2010 and 2.1997 -> 2.1985, one token at a time 2.2020. Needles 3/3 with both. **`NEO_HC_TAIL_MAX=8
  NEO_MVS_9=0` restore 0.7.0's arithmetic bit for bit**: the 28 golden answers are byte-identical to 0.7.0's with them,
  under the new names and the old. With the defaults 27 of 28 are, and the other differs in one phrase. Details in
  [Numerics](https://github.com/JahadTK/Project-Neo/wiki/Numerics).
- **A conversation branched far back resumes from what it shares.** A prompt that leaves the running conversation 4,096
  tokens or more before its end (an earlier message edited or regenerated in a long conversation, or a new question over
  the same long document) read everything again: the snapshot it shares went with the conversation being set aside, and
  the search then asked for a better one than that, which there was not. Now it continues from that snapshot: a 40K-token document asked a second question over
  its first 35.3K tokens reads 2,512 tokens (3.0 s) instead of 35,280 (38.9 s), with an answer byte-identical to a fresh
  server's.
- **Prompt path:** the expert combine takes four values per thread with all loads in flight (`NEO_COMBINE4`), sparse
  prompt attention requests the next K/V tile before using the current one (`NEO_ATTN_PF`), one-row F32 matrices skip the
  tiled GEMM (`NEO_ROW1`), and rows are gathered while the MTP catch-up runs and reused by it (`NEO_UP_EV`,
  `NEO_MTP_ROWS`). All give the same bits; together they are within the noise of prompt reading (+0.1 to 0.3%).
- **Speed, one card** (four runs each, 0.7.0 and 0.8.0 alternating, a fresh server per run, clocks logged; tokens/s): a
  code edit at temperature 1.0, which drafts long windows, 171.7 -> 183.8 (+7.1%), greedy 192.1 -> 201.8 (+5.1%). The rest
  is within noise: decode of fresh text (`bench.py`) 108.6 -> 109.5, after a 16.9K-token prompt 109.4 -> 110.4, drafting
  tasks at the start of the context 119.2 -> 120.3 and at ~15K tokens 104.9 -> 104.3, prompt reading at 4K / 15K / 64K
  tokens 888 / 891 / 891 -> 896 / 893 / 893 (runs 2 to 4 of each: 0.7.0's first run, on a cold card at a higher clock,
  read at 911 / 918 / 912).
  Several cards (`bench/cards.py`, two runs each, alternating): unchanged within noise, as these tasks rarely draft
  past 8 tokens; three conversations on three cards decode at 108.1 tokens/s each and 323.6 summed on 300-token answers
  (0.7.0: 108.5 and 324.4), 98.2 and 294.5 on 2,048-token answers (0.7.0: 99.3 and 298.0).
- **`sudo ./neo hardware disable` leaves nothing that could apply at boot:** the saved settings stay in
  `/etc/neo/hardware.json`, but with "apply at boot" off (also in its `.bak`), and disable says so; a helper enabled
  again starts by changing nothing. The live test puts back the saved file it found.
- **"Check for updates" on the web page** (Advanced tab): the server asks GitHub for the latest release when the button
  is clicked, and only then, and shows the installed version, the latest one and its release notes, and `./neo update`
  when it is newer. It works through the API key like every `/neo/` address, says so plainly when there is no network or
  GitHub's hourly limit is used up, and asks at most once a minute however often it is clicked. It never updates by itself.
- **The Hardware tab's helper puts everything back when it stops.** Until now, stopping it (and `sudo ./neo hardware
  disable`) gave the fans back to the board and, if a cap was set, reset the clocks, but left the cards' power limits and
  persistence mode and the processor's boost, governor and power limit as the page had set them. It now records the
  machine as it was before it first changed anything (`/etc/neo/hardware-before.json`: the limits and clocks the cards had,
  which another tool may have set, not their defaults) and puts all of it back; a helper restarted after a crash no longer
  takes its own fan settings for the board's. `server/tests/hardware_live.py` tests the tab on a real machine (`--dry`
  changes nothing).
- **Tests on GitHub** (`.github/workflows/tests.yml`, no card needed): setup, the pool, tool calls, images, the Anthropic
  API, the update check, constrained output on the model's real tokenizer with a CPU-only build of the constraint code
  (`engine/CMakeLists.txt`, `NEO_CPU_ONLY`), and the release engine built from the pinned toolchain.
  `.github/ci/run.sh` runs each step by hand.
- **Contexts up to 1M** (1,048,576 tokens, the model's own limit): `./neo config context 1M`, in setup and on the web
  page. Only setup's checks held it at 768K. At 1M prompts are read 512 tokens at a time (the larger chunks do not fit
  next to the index); a 1,003,754-token prompt was read in 36.5 minutes, and codes hidden at four depths of it (2, 33, 66
  and 97%) were all found. A full 1M conversation takes about 16 GB of system memory besides the n-gram table.
- **Stored conversations know the engine's arithmetic by themselves.** At load (about 1 s per card) the engine runs a
  fixed 340-token input through the paths that write what is stored (a prompt chunk, single tokens, and drafting windows
  of 4, 9, 12 and 15 tokens) and hashes the K/V rows, index keys and recurrent state they leave; that hash is part of what
  a stored conversation must match, where NEO_ARITH had to be raised by hand until now (`NEO_ARITH_PROBE=0` skips it, and
  then nothing stored is continued). The windows of 9 to 16 above change the hash, so **conversations stored by 0.7.0 are
  read again when they come back, not continued.**
- **With several cards, the oldest parked conversation goes first,** across all cards. Until now a card short of memory
  dropped (or stored) all of its own parked conversations, however recent, before any other card's. A conversation now
  counts as used when it last read a prompt or wrote a token (it was the time it was parked, which on several cards can be
  much later), the parked list stays in that order whatever is put back into it, and a card over its budget right after
  parking takes an older conversation of another card before one of its own. Each eviction is logged when it is decided
  (`neo: evicted: ...`: which conversation, how long ago it was used, which path chose it, dropped or to the drive, and the
  memory in use). Measured on two cards with `bench/evict_cards.py` (one card kept busy while conversations come and go on
  the other), four seeds: with storage on 93 of 93 evictions took the conversation used longest ago, without storage 84 of
  84 (0.7.0: 5 of 17 without storage). The test now reads the decision lines: before, a conversation sent to the drive
  was logged only when its write had finished, often after the request had returned, and was scored against the wrong
  turn.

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
