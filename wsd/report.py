"""Human-readable per-text WSD report, for eyeballing the model's picks."""
import logging

logger = logging.getLogger(__name__)


def write_report(path, groups, results, single_sense, note=''):
    """Write each target's context + options, with the chosen sense marked >>>."""
    lines = ['=' * 70, 'WSD report']
    if note:
        lines.append(f'note: {note}')
    n_targets = sum(len(t) for t in groups.values())
    lines.append(f'ambiguous targets: {n_targets} | single-sense auto-filled: '
                 f'{single_sense} | picks returned: {len(results)}')
    lines.append('=' * 70)
    lines.append('')
    for context, tgts in groups.items():
        lines.append(f'CONTEXT: {context!r}')
        for t in tgts:
            chosen = results.get(t['i'])
            lines.append(f'  "{t["word"]}" (lemma={t["lemma"]}, pos={t["pos"]})')
            for o in t['options']:
                mark = '>>>' if o['def_id'] == chosen else '   '
                dfn = o['definition']
                if len(dfn) > 110:
                    dfn = dfn[:107] + '...'
                lines.append(f'    {mark} {o["def_id"]}: {dfn}')
            lines.append('')
        lines.append('')
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    except OSError as e:
        logger.warning('WSD report write failed: %s', e)
