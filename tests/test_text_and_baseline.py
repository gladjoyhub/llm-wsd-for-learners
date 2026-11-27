import os

from wsd import lemmatize_tokens, lesk_picker, lists_to_text, tokenize_text
from wsd.io import line_numbers, load_senses, prepare_text

ROOT = os.path.join(os.path.dirname(__file__), '..')


def test_tokenize_text_records_line_breaks():
    words, line_changes, tokens = tokenize_text('\nThe bank\tis\n\nclosed.')
    assert words == ['The', 'bank', 'is', 'closed.']
    assert line_changes == [(-1, 1), (2, 2)]
    assert [t['w'] for t in tokens] == words
    assert lists_to_text(words, line_changes) == '\nThe bank is\n\nclosed.'


def test_lemmatize_fallback_splits_letter_runs_and_filters_unknown():
    tokens = [{'w': 'well-known'}, {'w': 'Bank,'}, {'w': 'at'}]
    tokens, lemmas = lemmatize_tokens(tokens, known_lemmas={'bank', 'known'}, nlp=False)
    assert tokens[0]['l'] == ['', 'known']     # 'well' unknown -> ''
    assert tokens[1]['l'] == ['bank']          # retried lower-cased
    assert tokens[2]['l'] == []                # under 3 letters: no sub-match
    assert lemmas == ['bank', 'known']


def test_line_numbers_follow_new_lines():
    assert line_numbers(5, [(1, 1), (3, 2)]) == [1, 1, 2, 2, 3]


def test_lesk_baseline_uses_context_overlap():
    batch = [{'context': 'I deposit money at the bank', 'targets': [{
        'i': 0, 'word': 'bank', 'lemma': 'bank',
        'options': [{'def_id': 1, 'definition': 'land along a river'},
                    {'def_id': 2, 'definition': 'a business that keeps money'}]}]}]
    assert lesk_picker(batch) == {0: 2}


def test_sample_files_are_consistent():
    senses = load_senses(os.path.join(ROOT, 'data', 'sample_senses.json'))
    assert '_comment' not in senses
    with open(os.path.join(ROOT, 'examples', 'sample_text.txt'), encoding='utf-8') as f:
        tokens, new_lines = prepare_text(f.read(), senses, nlp=False)
    assert len(line_numbers(len(tokens), new_lines)) == len(tokens)
    assert max(line_numbers(len(tokens), new_lines)) == 8
