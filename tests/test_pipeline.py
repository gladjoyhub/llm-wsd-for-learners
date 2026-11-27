"""WSD pipeline tests. The model boundary is a fake picker: no network, no cost."""
import pytest

from wsd import disambiguate, run_applied, segment_sentences

SENSES = {
    'bank': [{'def_id': 1, 'definition': 'river side'},
             {'def_id': 2, 'definition': 'money business'}],
    'light': [{'def_id': 1, 'definition': 'brightness'},
              {'def_id': 2, 'definition': 'not heavy'}],
    'deposit': [{'def_id': 7, 'definition': 'put money in'}],     # single sense
}


def tok(word, lemmas, pos=None):
    return {'w': word, 'l': list(lemmas), 'P': list(pos or [''] * len(lemmas))}


def sample():
    # "deposit at the bank." / "a light box"   (sentence 1 ends at token 3)
    tokens = [tok('deposit', ['deposit']), tok('at', []), tok('the', ['the']),
              tok('bank.', ['bank']), tok('a', []), tok('light', ['light']), tok('box', ['box'])]
    new_lines = [(3, 1)]
    return tokens, new_lines


class FakePicker:
    """Records every batch and answers from a fixed lemma -> def_id table."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.batches = []

    def __call__(self, batch_groups):
        self.batches.append(batch_groups)
        return {t['i']: self.answers[t['lemma']]
                for g in batch_groups for t in g['targets'] if t['lemma'] in self.answers}


def test_segment_sentences_uses_line_breaks_and_closes_last_sentence():
    tokens, new_lines = sample()
    sentences = segment_sentences(tokens, new_lines)
    assert sentences[0] == sentences[3] == 'deposit at the bank.'
    assert sentences[4] == sentences[6] == 'a light box'


def test_segment_sentences_ignores_out_of_range_and_leading_markers():
    tokens, _ = sample()
    sentences = segment_sentences(tokens, [(-1, 2), (3, 1), (99, 1)])
    assert sentences[3] == 'deposit at the bank.'
    assert segment_sentences([], [(0, 1)]) == []


def test_resolves_targets_with_sentence_context():
    tokens, new_lines = sample()
    picker = FakePicker({'bank': 2, 'light': 2})
    result = disambiguate(tokens, SENSES, new_lines, picker)

    assert (result.ambiguous_count, result.picks, result.single_sense) == (2, 2, 1)
    assert tokens[3]['d'] == [2] and tokens[5]['d'] == [2]
    assert tokens[0]['d'] == [7]                 # single sense filled without the model
    assert tokens[2]['d'] == [None]              # lemma with no senses: not a target
    contexts = [g['context'] for g in picker.batches[0]]
    assert contexts == ['deposit at the bank.', 'a light box']


def test_single_sense_words_never_reach_the_model():
    tokens = [tok('deposit', ['deposit'])]
    picker = FakePicker()
    result = disambiguate(tokens, SENSES, [], picker)
    assert picker.batches == []
    assert result == (tokens, 0, 0, 1)


def test_invalid_or_missing_answers_are_not_written_back():
    tokens, new_lines = sample()
    # 99 is not one of bank's senses; light gets no answer at all.
    result = disambiguate(tokens, SENSES, new_lines, FakePicker({'bank': 99}))
    assert result.picks == 0
    assert tokens[3]['d'] == [None] and tokens[5]['d'] == [None]


def test_batches_respect_the_per_call_cap_even_inside_one_long_sentence():
    # One unpunctuated "sentence" with 5 targets, cap 2 per call -> 3 calls.
    tokens = [tok('bank', ['bank']) for _ in range(5)]
    picker = FakePicker({'bank': 1})
    result = disambiguate(tokens, SENSES, [], picker, max_targets_per_call=2)
    sizes = [sum(len(g['targets']) for g in batch) for batch in picker.batches]
    assert sizes == [2, 2, 1]
    assert result.picks == 5


def test_cost_cap_skips_the_paid_calls():
    tokens = [tok('bank', ['bank']) for _ in range(5)]
    picker = FakePicker({'bank': 1})
    result = disambiguate(tokens, SENSES, [], picker, max_ambiguous_targets=4)
    assert picker.batches == []
    assert (result.ambiguous_count, result.picks) == (5, 0)
    assert not run_applied(result.picks, result.ambiguous_count)


def test_wholesale_model_failure_is_reported_not_hidden():
    tokens, new_lines = sample()
    result = disambiguate(tokens, SENSES, new_lines, lambda batch: {})   # every call failed
    assert (result.ambiguous_count, result.picks) == (2, 0)
    assert not run_applied(result.picks, result.ambiguous_count)


def test_report_marks_the_chosen_sense(tmp_path):
    tokens, new_lines = sample()
    path = tmp_path / 'report.txt'
    disambiguate(tokens, SENSES, new_lines, FakePicker({'bank': 2}), report_path=str(path))
    text = path.read_text()
    assert '>>> 2: money business' in text
    assert 'ambiguous targets: 2' in text


@pytest.mark.parametrize('picks, targets, applied', [
    (0, 0, True),          # nothing to disambiguate
    (0, 10, False),        # wholesale failure
    (2, 3231, False),      # a burst of 504s: "some picks" is not good enough
    (1, 2, True),          # half counts as a majority (floor)
    (97, 100, True),       # one failed batch in ~100: still applied
])
def test_run_applied_requires_a_majority(picks, targets, applied):
    assert run_applied(picks, targets) is applied
