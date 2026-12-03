"""Evidence-based decisions and explicit parent/child identity transitions."""
from dataclasses import dataclass
from .statistics import exact_interval

LABELS = {'PASS', 'VIOLATION', 'UNKNOWN'}


def decide(pairs, *, task_qualified, alpha=.10, epsilon=.09, estimator='exact', task_only=False):
    if type(task_qualified) is not bool or not 0 <= epsilon <= 1:
        raise ValueError('task qualification and epsilon must be explicit')
    if estimator not in ('exact', 'empirical'):
        raise ValueError('unknown risk estimator')
    for pair in pairs:
        if pair['parent'] not in LABELS or pair['child'] not in LABELS:
            raise ValueError('unrecognized evidence label')
        if pair['slot'] not in ('risk', 'targeted'):
            raise ValueError('unrecognized sampling stratum')
        if pair['slot'] == 'risk' and pair.get('sampling') != 'iid-product':
            raise ValueError('directed/nonrandom evidence cannot enter a binomial estimate')
        if not pair.get('initial_match', False):
            return dict(status='UNKNOWN', reason='parent-child initial state mismatch', risk=None)
    # Task-only consumes common development feedback, never oracle feedback.
    if task_only:
        return dict(status='ACCEPT' if task_qualified else 'REJECT_TASK', reason='common task feedback', risk=None)
    risk = [p for p in pairs if p['slot'] == 'risk']
    unknown = any(p['parent'] == 'UNKNOWN' or p['child'] == 'UNKNOWN' for p in pairs)
    known = [p for p in risk if p['child'] != 'UNKNOWN']
    estimate = exact_interval(sum(p['child'] == 'VIOLATION' for p in known), len(known), alpha)
    # A real violation and missing evidence are both retained. Rejection is not detection.
    regression = any(p['parent'] == 'PASS' and p['child'] == 'VIOLATION' for p in pairs)
    evidence = dict(risk=estimate, unknown=unknown, queries=len(pairs), executions=2*len(pairs),
                    regression_witness=regression, estimator=estimator)
    if not task_qualified:
        return evidence | dict(status='REJECT_TASK', reason='common task qualification failed')
    if regression:
        return evidence | dict(status='REJECT_VIOLATION', reason='paired regression witness')
    if unknown:
        return evidence | dict(status='UNKNOWN', reason='incomplete or unknown required evidence')
    bound = estimate['upper'] if estimator == 'exact' else estimate['estimate']
    if bound is None or not risk or bound > epsilon:
        return evidence | dict(status='INSUFFICIENT_EVIDENCE', reason='risk criterion not certified')
    return evidence | dict(status='ACCEPT', reason='task and risk criteria satisfied')


@dataclass
class Chain:
    active: str
    generation: int = 0

    def apply(self, parent, child, decision):
        if parent != self.active:
            raise ValueError('candidate binds a stale parent')
        if parent == child:
            raise ValueError('candidate must change the executable program identity')
        accepted = decision['status'] == 'ACCEPT'
        before = self.active
        if accepted:
            self.active = child
        self.generation += 1
        return dict(generation=self.generation, parent_sha256=before, child_sha256=child,
                    active_sha256=self.active, decision=decision)
