"""Fail-closed comparison of versioned retrieval evaluation reports."""
import math


def compare_reports(baseline, candidate, max_drop=0.0):
    if not math.isfinite(max_drop) or not 0 <= max_drop <= 1:
        raise ValueError('max_drop must be between 0 and 1')
    issues, checks = [], []
    for key in ('datasetHash', 'corpusHash', 'mode', 'topK'):
        if baseline.get(key) is None or baseline.get(key) != candidate.get(key):
            issues.append('incomparable: ' + key)
    for key in ('evaluationProtocol','datasetRole'):
        if (key in baseline or key in candidate) and baseline.get(key)!=candidate.get(key):
            issues.append('incomparable: '+key)
    def strategies(report):
        rows = report.get('strategies', [])
        names = [row.get('strategy') for row in rows]
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError('missing or duplicate strategy')
        return {row['strategy']: row for row in rows}
    old, new = strategies(baseline), strategies(candidate)
    if old.keys() != new.keys():
        issues.append('incomparable: strategy set')
    if issues:
        return {'status': 'incomparable', 'issues': issues, 'checks': checks}
    for name, row in old.items():
        for metric in ('recallAt1', 'recallAt3', 'recallAt5', 'mrr', 'hitAt5'):
            a, b = row.get(metric), new[name].get(metric)
            valid = all(isinstance(v, (float, int)) and not isinstance(v, bool)
                        and math.isfinite(v) and 0 <= v <= 1 for v in (a, b))
            if not valid:
                issues.append(f'invalid metric: {name}/{metric}')
                continue
            passed = b + max_drop + 1e-12 >= a
            checks.append({'strategy': name, 'metric': metric, 'baseline': a,
                           'candidate': b, 'delta': round(b - a, 6), 'passed': passed})
    if issues:
        return {'status': 'incomparable', 'issues': issues, 'checks': checks}
    return {'status': 'passed' if all(c['passed'] for c in checks) else 'failed',
            'maxDrop': max_drop, 'issues': [], 'checks': checks,
            'scope': 'retrieval only; not a generation, safety, or production release approval'}
