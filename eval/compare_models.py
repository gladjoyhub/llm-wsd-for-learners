"""Compare sense pickers on the same text: accuracy vs. hand labels, agreement,
and MEASURED token usage (from the API's usage_metadata, not estimates).

    python eval/compare_models.py --systems lesk
    python eval/compare_models.py --systems lesk gemini-3.5-flash-lite gemini-3.8-flash

A system is either 'lesk' (offline baseline) or a Gemini model id. This is how
the cheaper model was chosen for iconRead: same targets, both models, real
charges, then a read through every disagreement (see README).
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wsd import disambiguate, lesk_picker, run_applied   # noqa: E402
from wsd.io import line_numbers, load_senses, prepare_text  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')


def run_system(name, text, senses):
    """-> (picks {(token_i, sub_j): def_id}, targets {(i, j): info}, usage dict)"""
    tokens, new_lines = prepare_text(text, senses)
    usage = {}
    if name == 'lesk':
        picker = lesk_picker
    else:
        from wsd.gemini import GeminiSensePicker
        picker = GeminiSensePicker(model=name, usage=usage)
    result = disambiguate(tokens, senses, new_lines, picker)
    lines = line_numbers(len(tokens), new_lines)
    picks, targets = {}, {}
    for i, token in enumerate(result.tokens):
        for j, lemma in enumerate(token['l']):
            if len(senses.get(lemma, [])) > 1:          # ambiguous targets only
                targets[(i, j)] = {'word': token['w'], 'lemma': lemma, 'line': lines[i]}
                picks[(i, j)] = token['d'][j]
    return picks, targets, usage


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--systems', nargs='+', default=['lesk'])
    ap.add_argument('--text', default=os.path.join(ROOT, 'examples', 'sample_text.txt'))
    ap.add_argument('--senses', default=os.path.join(ROOT, 'data', 'sample_senses.json'))
    ap.add_argument('--gold', default=os.path.join(ROOT, 'examples', 'sample_gold.json'))
    ap.add_argument('--out', default='eval_report.txt')
    args = ap.parse_args()

    if any(s != 'lesk' for s in args.systems) and not os.environ.get('GEMINI_API_KEY'):
        sys.exit('GEMINI_API_KEY is not set (only the "lesk" system runs offline)')

    senses = load_senses(args.senses)
    with open(args.text, encoding='utf-8') as f:
        text = f.read()
    gold = {}
    if args.gold and os.path.exists(args.gold):
        with open(args.gold, encoding='utf-8') as f:
            gold = {k: v for k, v in json.load(f).items() if not k.startswith('_')}

    runs = {name: run_system(name, text, senses) for name in args.systems}
    targets = next(iter(runs.values()))[1]

    def definition(lemma, def_id):
        return next((o['definition'] for o in senses[lemma] if o['def_id'] == def_id), '(none)')

    out = ['=' * 78, 'WSD comparison', '=' * 78,
           f'text: {os.path.basename(args.text)} | ambiguous targets: {len(targets)}', '']

    for name, (picks, _t, usage) in runs.items():
        resolved = sum(1 for v in picks.values() if v is not None)
        line = f'{name:<28} resolved {resolved}/{len(picks)}'
        labeled = [k for k in picks if f'{targets[k]["line"]}:{targets[k]["lemma"]}' in gold]
        if not run_applied(resolved, len(picks)):
            # Same gate the pipeline uses: most model calls failed, so an
            # accuracy number would measure the outage, not the model.
            line += ' | RUN FAILED: most targets unresolved (see the logged cause above)'
        elif labeled:
            correct = sum(1 for k in labeled
                          if picks[k] == gold[f'{targets[k]["line"]}:{targets[k]["lemma"]}'])
            line += f' | accuracy {correct}/{len(labeled)} ({100 * correct / len(labeled):.0f}%)'
        if usage:
            line += (f' | tokens in {usage.get("prompt", 0):,} out {usage.get("candidates", 0):,}'
                     f' thinking {usage.get("thoughts", 0):,} ({usage.get("calls", 0)} call(s))')
        out.append(line)
    out.append('')

    for a, b in itertools.combinations(args.systems, 2):
        pa, pb = runs[a][0], runs[b][0]
        same = sum(1 for k in targets if pa.get(k) == pb.get(k))
        out.append(f'agreement {a} vs {b}: {same}/{len(targets)}')
        for k in targets:
            if pa.get(k) != pb.get(k):
                t = targets[k]
                out.append(f'  line {t["line"]} "{t["word"]}" ({t["lemma"]})')
                out.append(f'     {a}: {pa.get(k)}: {definition(t["lemma"], pa.get(k))}')
                out.append(f'     {b}: {pb.get(k)}: {definition(t["lemma"], pb.get(k))}')
        out.append('')

    report = '\n'.join(out) + '\n'
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(report)
    print(report)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
