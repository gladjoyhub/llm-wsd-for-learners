"""The Gemini boundary, exercised with a fake client (no network, no key)."""
import json
from types import SimpleNamespace

import pytest

from wsd import gemini

BATCH = [{'context': 'at the bank', 'targets': [{'i': 0, 'word': 'bank', 'lemma': 'bank',
                                                 'pos': 'NOUN', 'options': []}]}]


class FakeModels:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, []

    def generate_content(self, model, contents, config):
        self.calls.append((model, json.loads(contents), config))
        if self.error:
            raise self.error
        usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=10,
                                thoughts_token_count=0, total_token_count=110)
        return SimpleNamespace(text=self.text, usage_metadata=usage)


def fake_client(**kw):
    return SimpleNamespace(models=FakeModels(**kw))


def test_no_key_and_no_client_returns_empty(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    assert gemini.call_gemini_wsd(BATCH) == {}


def test_parses_answers_and_drops_malformed_items():
    pytest.importorskip('google.genai')
    client = fake_client(text=json.dumps([{'i': 0, 'def_id': 2}, {'i': 1}, 'junk']))
    usage = {}
    assert gemini.call_gemini_wsd(BATCH, client, model='m', usage=usage) == {0: 2}
    model, payload, config = client.models.calls[0]
    assert model == 'm' and payload == {'groups': BATCH}
    assert config.temperature == 0 and config.response_mime_type == 'application/json'
    assert usage == {'prompt': 100, 'candidates': 10, 'thoughts': 0, 'total': 110, 'calls': 1}


@pytest.mark.parametrize('client', [
    fake_client(error=TimeoutError('deadline')),     # network / hard timeout
    fake_client(text='not json'),                     # malformed reply
    fake_client(text=json.dumps({'i': 0})),           # JSON, but not an array
])
def test_failures_degrade_to_empty_and_are_logged(client, caplog):
    pytest.importorskip('google.genai')
    assert gemini.call_gemini_wsd(BATCH, client) == {}
    assert 'WSD Gemini' in caplog.text
