# Script lock

Qwen4 occasionally corrupts a Russian word by continuing it with a token of another script:
`всегдаhad`, `уменьшаютparasитные`, `Constituliруют`. The CJK guard
(`docs/LOGIT_BIAS.md`) removes Han/kana/hangul, but it deliberately does not touch Latin, and a
token-level ban cannot see that `had` is glued to `всегда`.

Corpus statistics on the 248 320-token Qwen4 vocabulary: there are **no** tokens that mix Cyrillic
and Latin inside one piece, so every such corruption is a boundary between two tokens. The second
token starts with a Latin letter and has no leading space, so the decoder concatenates the pieces
(`всегда` + `had`). The model has no way to repair this later: the word is already wrong.

`script_lock` closes exactly this boundary. For every decode row it reads the row's input token,
classifies its **last** character (Latin / Cyrillic / other), and subtracts `bias` from every
vocabulary token whose **first** character is the opposite script. A token that starts with a space
(` hello`) or punctuation is not touched, so legitimate English words, URLs, units and code
identifiers are still available — the model just has to start them after a space instead of
pasting them into a Russian word. Tokens that contain both scripts are banned in every context
(the current vocabulary has none, but another tokenizer could).

```
prev token "Тест"  (last = Cyrillic)
  candidate "Effective" (first = Latin, no leading space)  -> logits -= bias
  candidate " Effective" (leading space)                    -> unchanged
  candidate "Эффективный" (first = Cyrillic)                -> unchanged
```

The classification reads GGUF tokens through the GPT-2 byte-to-unicode alphabet (byte-level BPE),
so the inverse table must be the real inverse of `byte_to_codepoint`, not `codepoint - 256`.
`tests/cpu/script_lock.cpp` covers Cyrillic heads/tails, split UTF-8 characters and mixed tokens.

## Usage

```
seppia serve model.gguf --script-lock 100 ...
```

or `SEPPIA_SCRIPT_LOCK=100`. The value is the penalty in logits; `100` is effectively a hard ban
on cross-script word continuations and is the recommended setting. `0`/unset disables the feature.
The cost is one pass over the vocabulary per decode row (`m <= 8`), i.e. the same order as the
existing logit-bias pass.

## Measurements

20 runs, 5 Russian prompts × 4 seeds, thinking off, `max_tokens=700`, same server and sampler
(`temperature 0.7`, `top_p 0.95`, `top_k 20`):

| variant | glued distortions | mixed words | Latin words / total |
| --- | --- | --- | --- |
| base | 4 | 27 | 510 / 5165 |
| script-lock 100 | **0** | 29 | 426 / 5106 |

3 prod-like runs with thinking on (`max_tokens=4096`):

| variant | glued distortions | mixed words | Latin words / total |
| --- | --- | --- | --- |
| base | 4 | 16 | 269 / 3399 |
| script-lock 100 | **0** | 11 | 264 / 3134 |

"Glued" means a word that contains Cyrillic and a run of at least two Latin letters without a
hyphen or underscore (`всегдаhad`). Hyphenated technical compounds (`NVIDIA-картах`) are counted
as "mixed" but are not errors and are not affected by the lock.

Deterministic check with `temperature=0`:

```
prompt: Повтори без изменений: ТестEffective
base:            ТестEffective
script-lock 100: Тест Effective
```

The lock is independent of the drafter: the penalty is applied to the target logits of every
verification row, so a drafted token that would glue scripts is rejected by the normal
speculative-decoding acceptance rule.
# Word lock

`script_lock` fixes corruptions inside a word. It does not see a **separate** English word in the
middle of Russian prose (`более thirteen миллионов`, `в центре located`): the word starts after a
space, so it is a legitimate boundary for the script lock. `word_lock` adds a second, softer rule on
top: when the answer is Russian and the model is about to start a new word, tokens of the opposite
script receive a penalty.

The anchor is the prompt: the last 256 prompt tokens vote for the answer language
(`cyrillic >= 4 && cyrillic * 2 >= latin` → Russian; the mirrored rule → English). The lock is only
armed in the answer part, after the thinking block (`<|end_of_thought|>`), so English reasoning is
never touched.

Rules, applied to every decode row and to the last prefill row (the first token of the answer):

* **Word start** is a token that begins with a space, with `_` (byte-level BPE `Ġ` counts as a
  space), or that follows a token ending with a space, newline, tab, `_`, `-`, `:`, `;`, `—` or `–`.
* At a word start, a token whose first letter is **lowercase Latin** loses the full bias
  (`1000`) when the anchor is Russian. This kills `thirteen`, `located`, `typically` but keeps
  normal Russian terms.
* A token whose first letter is **uppercase Latin** (`GPU`, `NVIDIA`, `Python`) is allowed: proper
  nouns and technology names are legitimate in Russian text, and banning them made the model
  produce `на.python` and `ГП`.
* Tokens that consist only of `_` lose the full bias in prose: the model used a bare `_` as a
  word separator after its first trick (`Как_GPU_…) was blocked.
* Code blocks are exempt: the lock tracks ```` ``` ```` fences in the generated history and turns
  itself off inside a fence, so `def fibonacci_up_to(n):` and table cells with identifiers survive.
  Inline code that starts with a backtick is not classified at all.
* Punctuation is skipped when looking for the first letter (`—typically` is treated as `typically`),
  but backtick, `$` and `@` stop the scan, which keeps shell/`$VAR` snippets intact.

## Usage

```
seppia serve model.gguf --script-lock 100 --word-lock 1000 ...
```

or `SEPPIA_SCRIPT_LOCK=100`, `SEPPIA_WORD_LOCK=1000`. `word_lock` requires the tokenizer tables and
is a no-op without them. `1000` is effectively a hard ban for lowercase starts.

## Measurements

20 runs, 5 Russian prompts × 4 seeds, thinking off, `max_tokens=700`, same sampler:

| variant | glued distortions | mixed words | Latin words / total |
| --- | --- | --- | --- |
| base | 4 | 27 | 510 / 5165 |
| script-lock 100 | 0 | 29 | 426 / 5106 |
| script-lock 100 + word-lock 1000 | **0** | 18 | **267 / 5257** |

The remaining "mixed" words are hyphenated technical compounds (`GPU-код`, `AI-кластеров`), not
distortions. CJK characters: 0 in every variant.

Functional checks with the same binary:

```
"Напиши на Python функцию…"      -> "# Числа Фибоначчи до `n` на Python", clean Python block
"…как GPU делит работу на варпы" -> Russian text, terms only in parentheses; no `_`, no `typically`
"Напиши … о Москве" × 5 seeds    -> 0 English words, 0 CJK
```

## Agent loops

The first version of the anchor counted scripts over the last 256 rendered tokens. In an agent loop
the last message is the tool result — usually English JSON — so the anchor flipped to English and
the lock punished Russian in the final answer. The anchor is now computed in the chat layer from
the **last user message** (letters only, `cyr >= 8 && cyr*2 >= lat` → Russian, mirrored rule →
English) and travels with the request (`ChatRequest.answer_anchor` → `Job` → `Prompt` →
`ModelRuntime::set_answer_anchor`). The token heuristic stays only as a fallback when the request
does not carry an anchor (raw completions, bench).

Tool calls are exempt in two ways:

* tokens starting with `<` are markup (`<tool_call>`, `</tool_call>`, `<|im_start|>`) and are never
  classified as a Latin word start;
* after `<tool_call>` the lock turns itself off until `</tool_call>`, so JSON arguments and English
  queries inside the call are untouched. ` ` fences keep the same behaviour for code.

Verified on a two-step agent loop: after an English JSON tool result the answer stays Russian
(`В Москве сейчас снег, температура −3°C`), zero Latin words, zero CJK.
