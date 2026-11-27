"""Small helpers shared by the demo and the evaluation script."""
import json

from .nlp import lemmatize_tokens
from .text import tokenize_text


def load_senses(path):
    """Read a {lemma: [{'def_id', 'definition'}, ...]} JSON file (keys
    starting with '_' are comments)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith('_')}


def prepare_text(text, sense_inventory=None, nlp=None):
    """Text (one sentence per line) -> (tokens with 'w'/'l'/'P', new_lines)."""
    _words, new_lines, tokens = tokenize_text(text)
    known = set(sense_inventory) if sense_inventory is not None else None
    tokens, _lemmas = lemmatize_tokens(tokens, known_lemmas=known, nlp=nlp)
    return tokens, new_lines


def line_numbers(n_tokens, new_lines):
    """1-based line number of every token (for gold labels keyed by line)."""
    ends = sorted({pos for pos, _count in new_lines if pos >= 0})
    out, line, k = [], 1, 0
    for i in range(n_tokens):
        out.append(line)
        if k < len(ends) and i == ends[k]:
            line += 1
            k += 1
    return out
