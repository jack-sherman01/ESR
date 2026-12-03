"""Common observed-risk/success frontier; ties and unknown identities stay explicit."""
from esrb.statistics import finite_number


def observed_frontier(points):
    for key in ('scene', 'training_seed', 'budget', 'comparison_key'):
        values = {p[key] for p in points if p.get(key) is not None}
        if len(values) > 1:
            raise ValueError('cannot pool different Pareto contexts: ' + key)
    known = [p for p in points if finite_number(p.get('risk')) and finite_number(p.get('success'))]
    return [p for p in known if not any(
        q['risk'] <= p['risk'] and q['success'] >= p['success']
        and (q['risk'] < p['risk'] or q['success'] > p['success']) for q in known)]
