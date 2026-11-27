"""Sentence segmentation for the WSD context window."""
import logging

logger = logging.getLogger(__name__)


def segment_sentences(tokens, new_lines):
    """Map every token index to the text of the sentence that contains it.

    Sentence boundaries come from new_lines (see wsd.text.tokenize_text): each
    entry is (token_index, count) where token_index is the last token of a
    sentence -- a newline / sentence separator follows it. The sentence text is
    the context window handed to the model for the targets that fall inside it.
    """
    n = len(tokens)
    sentence_of_token = [''] * n
    if n == 0:
        return sentence_of_token
    # Token indices that close a sentence; drop the -1 "before first word" marker.
    bounds = sorted({entry[0] for entry in (new_lines or []) if entry and 0 <= entry[0] < n})
    if not bounds or bounds[-1] != n - 1:
        bounds.append(n - 1)        # the final token always closes the last sentence
    logger.debug('sentence-ending token indices: %s', bounds)
    start = 0
    for end in bounds:
        if end < start:
            continue
        sentence = ' '.join(tokens[k].get('w', '') for k in range(start, end + 1))
        for k in range(start, end + 1):
            sentence_of_token[k] = sentence
        start = end + 1
    return sentence_of_token
