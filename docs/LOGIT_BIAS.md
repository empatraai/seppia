# Logit bias guard

Qwen4-35B-A3B occasionally inserts Chinese characters into non-Chinese answers. The cause is in the
weights: the `lm_head` rows are normalized toward Han and ASCII tokens, so the Chinese equivalent of
a word can outrank the correct one at sampling time. It reproduces on BF16, FP8 and GGUF, in every
engine, and prompt instructions do not remove it.

`seppia serve` can apply a per-token bias table to the final logits. Values at or below `-100` are
hard exclusions (`-inf`); other values are added to the logit. The table is loaded once at startup
and applied after `lm_head`, before sampling, in both prefill and decode. Speculative drafts are
checked against the same biased logits, so a banned token cannot be accepted.

## Usage

```bash
seppia serve model.gguf --logit-bias guard_ru.f32 ...
```

`SEPPIA_LOGIT_BIAS_FILE` sets the same path. The flag is serve-wide: every request on that server
uses the table. Run a second server without the flag (or with another table) when a client needs CJK
output.

## File formats

- binary: little-endian `float32[vocab]`, exactly `vocab * 4` bytes;
- text: `id:value` pairs separated by commas or whitespace, for example `95726:-100,95744:-2.5`.

`NaN`, positive infinity, out-of-range ids, duplicate ids, and a table that bans the whole vocabulary
are rejected at startup. Negative infinity is written as `-100` in the text form and becomes `-inf`
when loaded.

## Generating a Russian guard

`tools/qwen4_lang_guard.py` reads `tokenizer.ggml.tokens` from a GGUF header, decodes the GPT-2 BPE
tokens back to bytes, scans the UTF-8 (including truncated sequences at the end of a token), and
writes a dense table:

```bash
python3 tools/qwen4_lang_guard.py --gguf macaq-q4km.gguf --out guard_ru --scripts han
```

`--scripts` accepts `han`, `kana`, `hangul`, `bopomofo`, `punct`, or a comma-separated combination.
The default `han` bans 55,659 of the 248,320 Qwen4 tokens (993 KiB). The stricter Russian-only profile
`--scripts han,kana,hangul,punct` bans 66,539 tokens (55,046 Han, 4,192 kana, 7,074 Hangul, 227 CJK
punctuation); no Cyrillic or ASCII token is touched. The outputs are `guard_ru.f32`
for the engine, `guard_ru.txt` for clients that send an id list, and `guard_ru.json` with the counts
and sample tokens.

## Measured

Five long Russian prompts (temperature 0.7, top-p 0.95, top-k 20, 4096 tokens):

| Configuration | Answers with Han |
|---|---:|
| no guard | 3 / 5 (1480, 8, 1 characters) |
| `--scripts han` | 0 / 5 |

The six-task quality battery scores 5/6 with and without the guard; the one failure is the existing
code-substring check (`n ** 2` against `**2`). On a 32k prompt the guard changed prefill from 14,521
to 14,451 tok/s and decode from 290.0 to 299.4 tok/s, inside run-to-run noise.

Long-context checks with `kv=seal4`, 524,288 tokens, DFlash2 and vision int4:

| Check | Result |
|---|---|
| English needle, 484,051 tokens | HIT, prefill 10,840 tok/s, decode 116.6 tok/s, wall 45.5 s |
| same prompt again | 484,051 reused tokens, wall 0.3 s |
| three codes at 10/50/90 %, 484,077 tokens | all three in order |
| Russian needle, 476,723 tokens | HIT, prefill 10,866 tok/s, decode 153.9 tok/s |
| Russian summary, 476,739 tokens | 1400 tokens, 0 Han, code mentioned |
| near-limit needle, 518,217 tokens | HIT, prefill 10,618 tok/s, wall 49.6 s |
| 518k context after the run | 23.45 GiB VRAM, 2.97 GiB parked |

## Limits

The guard lowers tokens; it does not repair weak language skills, misspellings, or wrong facts. A
hard Han ban also removes legitimate Chinese quotations and translation output, which is why it is
opt-in and serve-wide. It does not touch English words, code, or identifiers, so mixed Russian and
English technical text keeps working.
Cross-script word continuations (`всегдаhad`, `уменьшаютparasитные`) are not addressable from a
static token table because the damage happens at the boundary between two tokens. They are handled
by the per-step [script lock](SCRIPT_LOCK.md), which bans a token of the other script when it would
continue the current word without a space.
