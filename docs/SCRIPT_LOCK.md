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