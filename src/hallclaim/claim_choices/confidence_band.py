from collections import defaultdict
from dataclasses import dataclass
from math import fsum

from ..model import number, integer
from .contracts import canonical_order, render


@dataclass(frozen=True)
class Acceptance:
    minimum: float
    gap: float
    identity_field: str
    pool_cap: int
    score_tolerance: float
    confirmations: int
    reserve_slots: int
    reserve_gap: float


def configure(rule):
    source = rule.settings
    field = source.get('identity_field', 'entity')
    if not isinstance(field, str) or not field:
        raise ValueError('INVALID_IDENTITY_FIELD')
    return Acceptance(number(source.get('minimum', .13), 'acceptance minimum', 0, 20),
                      number(source.get('gap', .04), 'acceptance gap', 0, 20), field,
                      integer(source.get('pool_cap', 20), 'confidence pool', 2, 100),
                      number(source.get('secondary_tolerance', .12), 'secondary gap', 0, 5),
                      integer(source.get('manual_confirmation', 0), 'manual confirmation', 0, 6),
                      integer(source.get('reserve_slots', 1), 'reserve slots', 0, 10),
                      number(source.get('reserve_gap', .25), 'reserve protection gap', 0, 20))


def distinct(pool, field, maximum):
    grouped = defaultdict(list)
    for hit in canonical_order(pool)[:maximum]:
        identity = hit.row['attributes'].get(field)
        identity = identity if isinstance(identity, str) and identity else hit.key
        grouped[identity].append(hit)
    leaders = []
    for members in grouped.values():
        prime = members[0]
        agreement = fsum(hit.score for hit in members[1:3])
        # Multiple copies can raise support slightly without letting duplicates dominate.
        score = prime.score + min(.05*prime.score, .025*agreement)
        leaders.append((score, prime, len(members)))
    return sorted(leaders, key=lambda item: (-item[0], item[1].key))


def _natural(leaders):
    """Deterministic display order: the promoted composite score never reorders cards."""
    return sorted(leaders, key=lambda item: (-item[1].score, -item[1].row['revision'], item[1].key))


def _peer_gap(ordered, group):
    """Real score difference between the protected group's top two members (no promotion bonus)."""
    peers = [item for item in ordered if item[1].row['group'] == group]
    if len(peers) < 2:
        return None
    return round(peers[0][1].score - peers[1][1].score, 7)


def diverse_slots(leaders, limit, rule):
    """Pick the cards that occupy the limited display, reserving cross-group backup slots.

    The natural score order is authoritative for ranking. A leader from another group is
    promoted only while the dominant group's real top-two gap stays inside ``reserve_gap``:
    a clear front-runner keeps every slot, so diversity never distorts the ordering. Every
    considered card already cleared the hard score floor upstream.
    """
    ordered = _natural(leaders)
    empty = {'protected_group': None, 'peer_gap': None, 'reserve_capacity': 0,
             'reserve_slots': 0, 'promoted': [], 'passed_over': []}
    if not ordered or limit <= 0:
        return [], empty
    protected_group = ordered[0][1].row['group']
    gap = _peer_gap(ordered, protected_group)
    capacity = min(rule.reserve_slots, max(0, limit - 1))
    natural_keys = [item[1].key for item in ordered[:limit]]
    chosen_keys = [ordered[0][1].key]
    promoted = []
    if capacity and gap is not None and gap < rule.reserve_gap:
        for item in ordered[1:]:
            if len(promoted) >= capacity:
                break
            if item[1].row['group'] != protected_group and item[1].key not in chosen_keys:
                promoted.append(item[1].key)
                chosen_keys.append(item[1].key)
    by_key = {item[1].key: item for item in leaders}
    for item in ordered[1:]:
        if len(chosen_keys) >= limit:
            break
        if item[1].key not in chosen_keys:
            chosen_keys.append(item[1].key)
    chosen = _natural(by_key[key] for key in chosen_keys)
    visible = {item[1].key for item in chosen}
    # Protected-group cards that a pure rank order would have shown but promotion displaced.
    passed_over = [key for key in natural_keys if key not in visible]
    audit = {'protected_group': protected_group, 'peer_gap': gap, 'reserve_capacity': capacity,
             'reserve_slots': len(promoted), 'promoted': promoted, 'passed_over': passed_over}
    return chosen, audit


def confirmations(entry):
    signals = [piece for piece in entry.evidence if piece['type']=='operator_check']
    count = 0
    for confirmation in signals:
        if confirmation.get('agreeing_fields'):
            count += len(confirmation['agreeing_fields'])
        if 'point_watts' in confirmation and confirmation.get('dwell_minutes',0)>0:
            count += 1
    return count


def confidence_review(leaders, margin, rule):
    return {
        'tested_entities': len(leaders),
        'gap_spread': round(margin,7) if margin is not None else None,
        'nearby_matches': sum(leaders[0][0]-score <= rule.score_tolerance for score,_,_ in leaders[1:]),
        'required_confirmations': rule.confirmations,
        'observed_confirmations': confirmations(leaders[0][1]),
    }


def operator_decisions(rows, policy, promoted=()):
    display = []
    promoted = set(promoted)
    for score, candidate, copies in rows:
        result = render(candidate)
        checks = confirmations(candidate)
        if score < policy.minimum:
            decision = 'LOW_CONFIDENCE'
        elif checks < policy.confirmations:
            decision = 'MANUAL_VERIFICATION'
        elif copies>1:
            decision = 'MULTIPLE_REPORTS'
        else:
            decision = 'READY_FOR_REVIEW'
        result['acceptance_strength'] = round(score,7)
        result['supporting_entries'] = copies
        result['position'] = len(display)+1
        result['verification_code'] = decision
        result['slot_reason'] = 'CROSS_GROUP_BACKUP' if candidate.key in promoted else 'RANK_ORDER'
        display.append(result)
    return display


def decide(snapshot, request, cohort, entries, limit, rule):
    leaders = distinct(entries, rule.identity_field, rule.pool_cap)
    if not leaders:
        return {'items': [], 'decision': 'EMPTY_CANDIDATES'}
    if leaders[0][0] < rule.minimum:
        return {'items': [], 'decision': 'INSUFFICIENT_CONFIDENCE', 'observed': round(leaders[0][0], 7)}
    gap = leaders[0][0] - leaders[1][0] if len(leaders) > 1 else None
    review = confidence_review(leaders,gap,rule)
    manual = gap is not None and gap < rule.gap or review['observed_confirmations'] < rule.confirmations
    decision = 'NEEDS_REVIEW' if manual else 'SUGGESTED'
    shown, diversity = diverse_slots(leaders, limit, rule)
    items = operator_decisions(shown, rule, diversity['promoted'])
    groups = sorted({entry['group'] for entry in items})
    review['available_groups'] = groups
    review['sample_size'] = sum(copies for _, _, copies in shown)
    review['diversity'] = diversity
    return {'items':items,'decision':decision,'margin':review['gap_spread'],'verification':review}
