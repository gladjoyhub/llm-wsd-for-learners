"""Show, for every ambiguous word in a text, the meaning it has in its sentence.

    python examples/demo.py              # Gemini (needs GEMINI_API_KEY)
    python examples/demo.py --offline    # Lesk baseline, no network, no cost
    python examples/demo.py --text my.txt --senses my_senses.json --report report.txt
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wsd import disambiguate, lesk_picker, run_applied   # noqa: E402
from wsd.io import load_senses, prepare_text              # noqa: E402

HERE = os.path.dirname(__file__)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--text', default=os.path.join(HERE, 'sample_text.txt'))
    ap.add_argument('--senses', default=os.path.join(HERE, '..', 'data', 'sample_senses.json'))
    ap.add_argument('--offline', action='store_true', help='use the Lesk baseline instead of Gemini')
    ap.add_argument('--model', default=None, help='Gemini model id (default: GEMINI_WSD_MODEL or flash-lite)')
    ap.add_argument('--report', default=None, help='also write a full per-target report here')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    senses = load_senses(args.senses)
    with open(args.text, encoding='utf-8') as f:
        tokens, new_lines = prepare_text(f.read(), senses)

    if args.offline:
        picker = lesk_picker
    else:
        if not os.environ.get('GEMINI_API_KEY'):
            sys.exit('GEMINI_API_KEY is not set (or run with --offline)')
        from wsd.gemini import GeminiSensePicker
        picker = GeminiSensePicker(model=args.model)

    result = disambiguate(tokens, senses, new_lines, picker, report_path=args.report)

    definition = {(lemma, o['def_id']): o['definition']
                  for lemma, opts in senses.items() for o in opts}
    for token in result.tokens:
        for lemma, def_id in zip(token['l'], token['d']):
            if def_id is not None:
                print(f'{token["w"]:<12} {lemma:<8} -> {definition[(lemma, def_id)]}')

    print(f'\nresolved {result.picks}/{result.ambiguous_count} ambiguous word(s); '
          f'{result.single_sense} single-sense word(s) filled without a model call; '
          f'run applied: {run_applied(result.picks, result.ambiguous_count)}')


if __name__ == '__main__':
    main()
