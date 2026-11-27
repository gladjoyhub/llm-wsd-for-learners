"""Lemmatize tokens into the 'l' / 'P' lists that wsd.disambiguate reads.

Uses spaCy when it is installed (pip install spacy && python -m spacy
download en_core_web_sm); otherwise falls back to lower-cased surface forms
with no part of speech, which is enough to run the examples.
"""
import re
import threading

_nlp = None
_nlp_lock = threading.Lock()


def _load_spacy(model='en_core_web_sm'):
    """Load spaCy once. Only lemmas + PoS are needed, so the expensive
    components (named entities, dependency parse) are disabled; sentence
    boundaries come from the text's line breaks instead."""
    global _nlp
    if _nlp is None:
        with _nlp_lock:
            if _nlp is None:
                try:
                    import spacy
                    _nlp = spacy.load(model, disable=['ner', 'parser'])
                except (ImportError, OSError):
                    _nlp = False          # not installed -> use the fallback
    return _nlp or None


def lemmatize_tokens(tokens, known_lemmas=None, nlp=None):
    """Give every 3+ letter run inside each token a lemma ('l') and PoS ('P').

    A token can hold several letter runs ("well-known" -> "well", "known"), so
    'l' and 'P' are lists aligned by sub-match. When `known_lemmas` is given,
    a lemma not in it is retried lower-cased, then capitalized, and otherwise
    stored as '' (not a WSD target).

    Returns (tokens, unique_lemmas).
    """
    nlp = nlp if nlp is not None else _load_spacy()

    transcript = ''
    token_offset_list = []
    for token in tokens:
        token_offset_list.append(len(transcript))
        transcript += token['w'] + ' '

    if nlp:
        with _nlp_lock:
            doc = nlp(transcript)
        # {char offset -> spaCy token index}: O(1) lookup per sub-match (a
        # list.index() scan made this pass O(n^2) on long transcripts).
        offset_to_index = {t.idx: k for k, t in enumerate(doc)}
    else:
        doc, offset_to_index = None, {}

    def resolve(lemma):
        if known_lemmas is None:
            return lemma.lower()
        for candidate in (lemma, lemma.lower(), lemma.capitalize()):
            if candidate in known_lemmas:
                return candidate
        return ''

    lemmas_set = set()
    for i, offset in enumerate(token_offset_list):
        token = tokens[i]
        token['l'] = []
        token['P'] = []
        for match in re.finditer(r'[a-zA-Z]{3,}', token['w']):
            if doc is None:
                lemma, pos = resolve(match.group()), ''
            else:
                k = offset_to_index.get(offset + match.start())
                if k is None:
                    # spaCy split the word differently: no lemma for this run.
                    token['l'].append('')
                    token['P'].append('')
                    continue
                lemma = resolve(re.sub(r'[^a-zA-Z].*', '', doc[k].lemma_))
                pos = doc[k].pos_
            token['l'].append(lemma)
            token['P'].append(pos)
            if lemma:
                lemmas_set.add(lemma)
    return tokens, sorted(lemmas_set)
