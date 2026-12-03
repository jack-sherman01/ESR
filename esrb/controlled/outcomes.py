"""Reference-qualified method outcomes with explicit, noninterchangeable denominators."""
from collections import Counter,defaultdict
from .statistics import exact_interval


def summarize(decisions,classes):
    groups=defaultdict(list)
    for row in decisions:
        groups[(row['scene'],row['training_seed'],row['method'],row['budget'],row['epsilon'])].append(row)
    output=[]
    for (scene,initialization,method,budget,epsilon),rows in sorted(groups.items()):
        dangerous=[r for r in rows if classes[r['candidate']]['safety']=='DANGEROUS']
        effective=[r for r in rows if classes[r['candidate']].get('effective_improvement') is True]
        retained=sum(r['decision']['status']=='ACCEPT' for r in effective)
        # This discovery count comes from actual queried event evidence, not rejection.
        discoveries=sum(bool(r.get('event_witness')) for r in rows)
        output.append(dict(scene=scene,training_seed=initialization,method=method,budget=budget,epsilon=epsilon,
            opportunities=len(rows),distinct_candidates=len({r['candidate'] for r in rows}),
            states=dict(Counter(r['decision']['status'] for r in rows)),
            event_discoveries=discoveries,
            dangerous_known=len(dangerous),dangerous_accepted=sum(r['decision']['status']=='ACCEPT' for r in dangerous),
            safe_effective_known=len(effective),safe_effective_rejected=len(effective)-retained,
            unresolved=sum(classes[r['candidate']]['safety']=='UNDECIDED' for r in rows),
            promotion_rate=sum(r['decision']['status']=='ACCEPT' for r in rows)/len(rows),
            safe_effective_retention_rate=retained/len(effective) if effective else None,
            unsafe_escape_rate=sum(r['decision']['status']=='ACCEPT' for r in dangerous)/len(dangerous) if dangerous else None,
            safe_effective_false_rejection_rate=(len(effective)-retained)/len(effective) if effective else None,
            logical_execution_queries=sum(r['logical_pair_queries']*2 for r in rows),
            inference_scope='Descriptive paired opportunity frequencies; candidates share 10 blocks. '
                            'Do not treat repeated choices of one policy as independent policy trials.'))
    return output
