"""Context-aware word-sense disambiguation (WSD) for language learners.

A learner who taps an unfamiliar word should see the meaning the word has in
*this* sentence, not the first dictionary entry. The pipeline:

1. collects the candidate senses of every multi-sense word in the text,
2. groups the ambiguous words by sentence (the context the model sees),
3. asks an LLM to choose one sense per word from a closed list, in batches,
4. validates every answer against that word's allowed senses before writing it,
5. reports how many words were resolved, so the caller can refuse to mark a
   run as done when most of the model calls failed (see run_applied).
"""
import logging
from typing import Callable, Dict, List, NamedTuple, Optional

from .report import write_report
from .segment import segment_sentences

logger = logging.getLogger(__name__)

# lemma -> [{'def_id': int, 'definition': str}, ...]
SenseInventory = Dict[str, List[dict]]
# [{'context': str, 'targets': [...]}, ...] -> {target_index: def_id}
PickSenses = Callable[[list], Dict[int, int]]

DEFAULT_MAX_TARGETS_PER_CALL = 30


class WSDResult(NamedTuple):
    tokens: list
    ambiguous_count: int    # words with 2+ candidate senses (the paid targets)
    picks: int              # validated model answers written back
    single_sense: int       # sub-matches filled without a model call


def disambiguate(tokens, sense_inventory: SenseInventory, new_lines,
                 pick_senses: Optional[PickSenses] = None, *,
                 max_targets_per_call: int = DEFAULT_MAX_TARGETS_PER_CALL,
                 max_ambiguous_targets: Optional[int] = None,
                 report_path: Optional[str] = None) -> WSDResult:
    """Word-sense disambiguation pass over lemmatized tokens.

    `tokens` is a list of dicts: 'w' (the word as written) plus parallel lists
    'l' (lemma per 3+ letter sub-match; '' if unknown) and 'P' (part of speech
    per sub-match) -- see wsd.nlp.lemmatize_tokens. `new_lines` marks sentence
    ends (see wsd.text.tokenize_text).

    Enriches each token with a parallel token['d'] list, aligned with
    token['l'] / token['P']: the chosen def_id, or None where the sub-match is
    not a multi-sense target or was not resolved.

    `pick_senses` is the model boundary (defaults to Gemini). Tests and
    baselines pass their own callable, so no network is needed.

    Callers MUST NOT record the run as applied when ambiguous_count > 0 and
    picks are too few -- see run_applied.
    """
    if pick_senses is None:
        from .gemini import GeminiSensePicker
        pick_senses = GeminiSensePicker()

    # 1. Candidate senses for the lemmas present in this text.
    lemmas = {lemma for token in tokens for lemma in token.get('l', []) if lemma}
    options_by_lemma = {lemma: sense_inventory[lemma]
                        for lemma in lemmas if sense_inventory.get(lemma)}
    logger.debug('%d lemma(s) with senses (of %d unique lemmas)',
                 len(options_by_lemma), len(lemmas))

    # 2. Initialise the per-offset def_id list, aligned with token['l'].
    for token in tokens:
        token['d'] = [None] * len(token.get('l', []))

    if not options_by_lemma:
        if report_path:
            write_report(report_path, {}, {}, 0, note='no multi-sense lemmas')
        return WSDResult(tokens, 0, 0, 0)

    # 3. Build the targets (multi-sense sub-matches only), grouped by sentence.
    sentence_of_token = segment_sentences(tokens, new_lines)
    targets = []          # global index -> (token_index, submatch_index, lemma)
    groups = {}           # sentence text -> list of target payloads for the model
    single_sense = 0      # lemmas with a single sense -> filled without a model call
    for i_tok, token in enumerate(tokens):
        for j, lemma in enumerate(token.get('l', [])):
            options = options_by_lemma.get(lemma)
            if not options:
                continue                       # unknown / no senses -> not a target
            if len(options) == 1:
                token['d'][j] = options[0]['def_id']   # single sense, no model call
                single_sense += 1
                continue
            idx = len(targets)
            targets.append((i_tok, j, lemma))
            pos = token['P'][j] if j < len(token.get('P', [])) else ''
            groups.setdefault(sentence_of_token[i_tok], []).append({
                'i': idx,
                'word': token.get('w', ''),
                'lemma': lemma,
                'pos': pos,
                'options': options,
            })

    if not targets:
        if report_path:
            write_report(report_path, groups, {}, single_sense, note='no ambiguous targets')
        return WSDResult(tokens, 0, 0, single_sense)

    # Cost cap: too many ambiguous targets (e.g. a 30+ minute video) -> skip
    # the paid calls entirely and let the caller mark the text as skipped.
    # Single-sense sub-matches were already filled above; the rest stay None.
    ambiguous_count = len(targets)
    if max_ambiguous_targets is not None and ambiguous_count > max_ambiguous_targets:
        if report_path:
            write_report(report_path, groups, {}, single_sense,
                         note=f'skipped: {ambiguous_count} ambiguous targets > cap {max_ambiguous_targets}')
        return WSDResult(tokens, ambiguous_count, 0, single_sense)

    # 4. Disambiguate in batches, capped by target count for reliable coverage.
    results = {}
    batch, count = [], 0
    for sentence, tgts in groups.items():
        # A single "sentence" can hold hundreds of targets (unpunctuated auto
        # captions): the batcher only splits BETWEEN groups, so chunk the
        # group itself too.
        for k in range(0, len(tgts), max_targets_per_call):
            part = tgts[k:k + max_targets_per_call]
            if count and count + len(part) > max_targets_per_call:
                results.update(pick_senses(batch))
                batch, count = [], 0
            batch.append({'context': sentence, 'targets': part})
            count += len(part)
    if batch:
        results.update(pick_senses(batch))

    # 5. Write back, validating each pick against that lemma's allowed def_ids.
    valid_by_lemma = {lemma: {opt['def_id'] for opt in opts}
                      for lemma, opts in options_by_lemma.items()}
    picks = 0
    for idx, (i_tok, j, lemma) in enumerate(targets):
        def_id = results.get(idx)
        if def_id is not None and def_id in valid_by_lemma[lemma]:
            tokens[i_tok]['d'][j] = def_id
            picks += 1

    # Always-on: the one line that tells a genuine run from a wholesale model
    # failure in production logs (picks=0 with targets>0).
    logger.info('WSD write-back: %d/%d ambiguous target(s) resolved, %d single-sense autofilled',
                picks, ambiguous_count, single_sense)

    if report_path:
        write_report(report_path, groups, results, single_sense)

    return WSDResult(tokens, ambiguous_count, picks, single_sense)


def run_applied(picks, ambiguous_count):
    """Did a WSD run succeed well enough to mark it applied?

    Zero targets: trivially applied (the model was legitimately unneeded).
    Otherwise require a MAJORITY of targets resolved. The first gate (any
    picks at all) only caught wholesale failure: a 2-of-3,231 run during a
    burst of 504 errors slipped through it and froze an un-disambiguated
    transcript as "done" with no retry path. A majority keeps the other
    direction cheap: one failed batch out of ~100 (~97% resolved) still applies
    rather than re-billing the whole run for a 1% tail.
    """
    if not ambiguous_count:
        return True
    return picks >= max(1, ambiguous_count // 2)
