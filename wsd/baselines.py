"""A no-LLM baseline: simplified Lesk (word overlap between context and gloss).

Useful offline (no API key, no cost) and as a floor when comparing models.
"""
import re

_STOP = {
    'the', 'and', 'for', 'that', 'this', 'with', 'from', 'are', 'was', 'were',
    'you', 'your', 'its', 'not', 'but', 'has', 'have', 'had', 'into', 'out',
    'one', 'all', 'any', 'can', 'very', 'such', 'something', 'someone', 'used',
}


def _content_words(text):
    return {w for w in re.findall(r'[a-z]{3,}', text.lower()) if w not in _STOP}


def lesk_picker(batch_groups):
    """Same contract as the LLM picker: batch_groups -> {target_index: def_id}.

    Picks the sense whose definition shares the most content words with the
    context sentence (ties -> the first-listed sense)."""
    picks = {}
    for group in batch_groups:
        context = _content_words(group['context'])
        for target in group['targets']:
            context_wo_target = context - {target['word'].lower().strip('.,;:!?'), target['lemma']}
            best = max(target['options'],
                       key=lambda o: len(context_wo_target & _content_words(o['definition'])))
            picks[target['i']] = best['def_id']
    return picks
