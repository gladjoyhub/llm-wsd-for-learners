"""The paid boundary: one batched, schema-constrained Gemini call.

Everything else in the package is plain Python and testable offline; tests
replace this module's call with a fake picker (see tests/).
"""
import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv('GEMINI_WSD_MODEL', 'gemini-3.5-flash-lite')
DEFAULT_TIMEOUT_MS = int(os.getenv('GEMINI_WSD_TIMEOUT_MS', '120000'))
# Pinned: newer google-genai releases default to the 'v1' API, which does not
# serve every model id (the '-latest' aliases 404 there); production runs on
# 'v1beta'.
API_VERSION = os.getenv('GEMINI_API_VERSION', 'v1beta')

INSTRUCTIONS = (
    'You are a word-sense disambiguation engine. For each target word, pick '
    'the single option whose definition best matches how the word is used in '
    'its context sentence. Return one result per target, echoing its "i" and '
    'the chosen "def_id". The "def_id" MUST be one of that target\'s options.'
)

_clients = {}
_clients_lock = threading.Lock()


def gemini_client(api_key=None, timeout_ms=None):
    """One genai.Client (and its HTTP pool) per (key, timeout), reused across
    batches -- a 2,000-target run used to build ~67 clients."""
    from google import genai
    from google.genai import types
    api_key = api_key or os.getenv('GEMINI_API_KEY', '')
    timeout_ms = int(timeout_ms or DEFAULT_TIMEOUT_MS)
    key = (api_key, timeout_ms)
    with _clients_lock:
        client = _clients.get(key)
        if client is None:
            client = _clients[key] = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms, api_version=API_VERSION))
        return client


def _add_usage(usage, response):
    """Accumulate real token counts (from usage_metadata) so cost comparisons
    use measured numbers, not estimates."""
    um = getattr(response, 'usage_metadata', None)
    if usage is None or um is None:
        return
    usage['prompt'] = usage.get('prompt', 0) + (getattr(um, 'prompt_token_count', 0) or 0)
    usage['candidates'] = usage.get('candidates', 0) + (getattr(um, 'candidates_token_count', 0) or 0)
    usage['thoughts'] = usage.get('thoughts', 0) + (getattr(um, 'thoughts_token_count', 0) or 0)
    usage['total'] = usage.get('total', 0) + (getattr(um, 'total_token_count', 0) or 0)
    usage['calls'] = usage.get('calls', 0) + 1


def call_gemini_wsd(batch_groups, client=None, *, model=None, api_key=None, usage=None):
    """Send one batch of {context, targets} groups to Gemini and return
    {target_index: chosen_def_id}.

    Uses a strict JSON response schema so the reply is always parseable. Returns
    {} on any failure (missing key/SDK, network, bad JSON) so the caller simply
    leaves those targets unresolved rather than crashing the pipeline.
    """
    api_key = api_key or os.environ.get('GEMINI_API_KEY')
    if not api_key and client is None:
        logger.warning('WSD Gemini call skipped: GEMINI_API_KEY is not set')
        return {}

    try:
        from google.genai import types
    except ImportError:
        logger.warning('WSD Gemini call skipped: google-genai SDK not installed')
        return {}

    model = model or DEFAULT_MODEL
    payload = json.dumps({'groups': batch_groups}, ensure_ascii=False)

    response_schema = types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            properties={
                'i': types.Schema(type=types.Type.INTEGER),
                'def_id': types.Schema(type=types.Type.INTEGER),
            },
            required=['i', 'def_id'],
        ),
    )

    try:
        # Hard per-request timeout (set on the client). Without it a hung call
        # stalls the whole pipeline; on timeout the except below returns {}
        # and the pipeline degrades gracefully.
        client = client or gemini_client(api_key)
        response = client.models.generate_content(
            model=model,
            contents=payload,
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCTIONS,
                response_mime_type='application/json',
                response_schema=response_schema,
                temperature=0,
                # No thinking_config: the flash-lite model rejected the field on
                # text requests (400 INVALID_ARGUMENT, found by bisection after
                # a production outage), and it does not think anyway. If this
                # is ever pointed at a thinking-capable model, add budget
                # control and re-benchmark cost first.
            ),
        )
        _add_usage(usage, response)
        data = json.loads(response.text)
    except Exception:
        # Degrade gracefully (contract above) but never silently: this line is
        # what names the cause in the logs -- invalid key, wrong model id,
        # 429 quota, network, or the hard timeout.
        logger.warning('WSD Gemini call failed (model=%s, %d group(s))',
                       model, len(batch_groups), exc_info=True)
        return {}

    if not isinstance(data, list):
        logger.warning('WSD Gemini reply was not a JSON array (model=%s)', model)
        return {}
    return {item['i']: item['def_id']
            for item in data
            if isinstance(item, dict) and 'i' in item and 'def_id' in item}


class GeminiSensePicker:
    """Callable sense picker for wsd.disambiguate: batch_groups -> {i: def_id}.

    Holds one client for the whole run and, if given a dict, accumulates the
    measured token usage of every call into it.
    """

    def __init__(self, model=None, api_key=None, timeout_ms=None, usage=None):
        self.model = model or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get('GEMINI_API_KEY')
        self.timeout_ms = timeout_ms
        self.usage = usage
        self._client = None

    def __call__(self, batch_groups):
        if self._client is None and self.api_key:
            try:
                self._client = gemini_client(self.api_key, self.timeout_ms)
            except ImportError:
                logger.warning('WSD Gemini call skipped: google-genai SDK not installed')
                return {}
        return call_gemini_wsd(batch_groups, self._client, model=self.model,
                               api_key=self.api_key, usage=self.usage)
