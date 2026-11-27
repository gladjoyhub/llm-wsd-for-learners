# llm-wsd-for-learners

**Show a language learner the meaning a word has in *this* sentence, not the first dictionary entry.**

When a learner taps *bank* in "We had a picnic on the bank of the river", a dictionary app shows the money sense first. This package picks the right sense for every ambiguous word in a text: it gives a large language model the sentence and a **closed list** of candidate senses, makes it answer in a strict JSON schema, and **checks every answer** before it reaches the learner.

The code is extracted from [iconRead](https://iconread.com), an English-learning web app I build and run alone. iconRead turns a learner's own YouTube videos, articles and photos of book pages into lessons: tap a word to see its meaning in context, with pictures and audio. The app's source is private. This repository is the word-meaning pipeline, adapted to run on its own: Django models and settings are replaced by plain Python inputs, and the logic and its safeguards are the production code.

```
text ──► tokenize (keep line breaks) ──► lemmatize ──► group ambiguous words by sentence
     ──► batched LLM calls (JSON schema, closed choices) ──► validate ──► write back
     ──► "most words resolved?" gate ──► mark the text done, or leave it for a retry
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gemini,dev]"
pytest                                   # 24 tests, no network, no API key
python examples/demo.py --offline        # Lesk baseline: no key, no cost
GEMINI_API_KEY=... python examples/demo.py
```

Optional: `pip install -e ".[spacy]" && python -m spacy download en_core_web_sm` for real lemmas and part-of-speech tags (without spaCy, lower-cased words are used as lemmas).

Library use:

```python
from wsd import disambiguate, run_applied
from wsd.io import load_senses, prepare_text

senses = load_senses('data/sample_senses.json')        # {lemma: [{def_id, definition}, ...]}
tokens, new_lines = prepare_text(open('examples/sample_text.txt').read(), senses)
result = disambiguate(tokens, senses, new_lines)       # Gemini by default
if run_applied(result.picks, result.ambiguous_count):
    ...  # save; token['d'][j] is the chosen def_id for sub-word j
```

## Design decisions

**Closed choices, not open questions.** The model never writes a definition. It returns `{"i": target, "def_id": choice}` pairs under a response schema, at temperature 0, so every reply parses and every answer maps to a vetted dictionary sense. The learner never sees text the model made up.

**Validate before writing.** An answer is kept only if its `def_id` is one of that word's candidates ([`pipeline.py`](wsd/pipeline.py), step 5). A wrong-but-valid sense is possible; an impossible one is not.

**Context is the sentence.** Targets are grouped by sentence (from the text's line breaks), and each group is sent with its sentence once, which keeps prompts short and the model focused.

**Batching for cost and reliability.** At most 30 targets per call, and a single very long "sentence" (for example, unpunctuated auto-captions) is chunked too. One HTTP client is reused across batches. Words with a single sense are filled without a model call.

**A cost cap.** Texts with more ambiguous words than a set limit (a 30-minute video) skip the paid calls entirely instead of running up a bill.

**Fail soft, but never silently.** Each call has a hard timeout. Any failure (bad key, wrong model id, quota, network, malformed JSON) returns "no answers" for that batch and is logged with its cause. The rest of the text still works, and the logs say why.

**The acceptance gate: a majority of words must be resolved** ([`run_applied`](wsd/pipeline.py)). This came from two production incidents:

1. The model calls were all failing quietly, and texts were marked "done" with no senses at all. Fix: a run with targets but zero valid answers is not applied, so it stays eligible for a retry.
2. Later, during a burst of 504 errors, a run resolved **2 of 3,231** words. "At least one answer" passed it, and the transcript froze as done. Fix: require a majority. One failed batch out of about 100 (~97% resolved) still passes, so a small tail never re-bills a whole run.

**The model boundary is injectable.** `disambiguate(..., pick_senses=...)` takes any callable from batches to answers: Gemini in production, a fake in tests, a [Lesk baseline](wsd/baselines.py) offline. That is what lets the whole pipeline be tested without a network.

## Choosing the model: measured, not guessed

Before wiring this into iconRead I ran the same 130 ambiguous words (a real video transcript excerpt, 5 batches) through two Gemini models and compared **actual charges** and the picks themselves. The harness was a version of [`eval/compare_models.py`](eval/compare_models.py).

| model | cost | tokens | time | same pick as the larger model |
|---|---|---|---|---|
| gemini-3.5-flash, thinking on | $0.34 | ~105k (thinking was ≈92% of the cost) | 2 min 21 s | (reference) |
| gemini-flash-lite, thinking off | **$0.01** | 38k | 11 s | 79% |

Reading all 27 disagreements: about 11 were ties (function words, or no listed sense fits), about 5 went to the small model, about 11 to the larger one, and only about 6 clearly mattered to a learner (idioms such as "left behind", plus one wrong part of speech). By that rough manual review the larger model was about 5 points more accurate on content words. For words a learner actually looks up, **~34× cheaper for ~5% lower quality** was the right trade, and iconRead runs a flash-lite model in production.

Limits, to be direct: one text and 130 words is a small sample, and the accuracy comparison was a manual read, not a labeled benchmark. `eval/compare_models.py` now supports hand-labeled gold senses (`examples/sample_gold.json`) for exactly that reason. On the tiny sample here (9 labeled words), the Lesk baseline scores 6/9 and gemini-3.5-flash-lite scores 9/9 in one call (1,126 input and 147 output tokens). Lesk misses exactly the cases that need the sentence: "deposit this check at the bank", "the county fair", "a high note on the violin". Nine words show the method, not a result.

## Layout

```
wsd/pipeline.py    disambiguate() + run_applied(): grouping, batching, cost cap, validation
wsd/gemini.py      the paid boundary: schema-constrained call, timeout, usage capture
wsd/segment.py     token -> sentence context
wsd/text.py        whitespace tokenizer that records line breaks (sentence ends)
wsd/nlp.py         lemma + part of speech per 3+ letter run (spaCy, with a fallback)
wsd/baselines.py   simplified Lesk, the no-LLM floor
wsd/report.py      human-readable report: each word, its options, the pick marked >>>
eval/compare_models.py   compare pickers: accuracy vs gold, agreement, measured tokens
tests/             24 tests; the model is always faked
```

## Notes

- The sense inventory here is a tiny hand-written sample. In iconRead it is WordNet plus OED headwords in PostgreSQL; the quality of the inventory bounds the quality of the picks.
- A natural next step is filtering candidate senses by part of speech before the call, which would remove the wrong-part-of-speech class of errors.

Author: Jun Ouyang · [iconread.com](https://iconread.com)
