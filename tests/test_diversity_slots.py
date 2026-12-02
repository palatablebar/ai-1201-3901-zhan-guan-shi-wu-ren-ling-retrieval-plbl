from dataclasses import asdict, replace

from hallclaim.proof_strength.contracts import Cohort
from hallclaim.claim_choices.confidence_band import configure, distinct, diverse_slots
from hallclaim.claim_choices.service import choose_with_metrics
from hallclaim.model import Candidate, Request, record
from tests.fixture import Base, QUERY, SAMPLE


def make_hit(key, score, group, *, revision=1, entity=None, relevance=None, signal=1.0):
    row = record(SAMPLE | {'key': key, 'group': group, 'revision': revision,
                           'attributes': {'entity': entity or key}})
    if relevance is None:
        return Candidate(key, row, score, signal=signal)
    return Candidate(key, row, relevance, signal=signal)


def rule(**overrides):
    settings = {'reserve_slots': 1, 'reserve_gap': .25, 'minimum': .1}
    settings.update(overrides)
    return configure(type('Policy', (), {'settings': settings})())


class TestDiverseSlots(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.snapshot = self.desk.catalog.read()
        self.request = Request.parse(QUERY)

    def choose(self, hits, limit=2, **settings):
        policy = {'selection': {'floor': .08, 'request_cap': 15, **settings}}
        state = replace(self.snapshot, policy=policy)
        return choose_with_metrics(state, replace(self.request, limit=limit), Cohort(), hits)

    def test_cross_group_backup_fills_reserved_slot_when_peer_gap_is_tight(self):
        # Two umbrella leaders are close (gap 0.10 < 0.25); the textile backup earns a slot.
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .70, 'umbrella', entity='e-b'),
                make_hit('tex-a', .60, 'textile', entity='e-c')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'tex-a'])
        audit = out['verification']['diversity']
        self.assertEqual(audit['protected_group'], 'umbrella')
        self.assertEqual(audit['promoted'], ['tex-a'])
        self.assertEqual(audit['passed_over'], ['umb-b'])
        self.assertEqual(audit['peer_gap'], .10)
        reasons = {item['key']: item['slot_reason'] for item in out['items']}
        self.assertEqual(reasons['tex-a'], 'CROSS_GROUP_BACKUP')
        self.assertEqual(reasons['umb-a'], 'RANK_ORDER')

    def test_clear_front_runner_keeps_every_slot_without_promotion(self):
        # A wide real gap (0.40 >= 0.25) means no diversity promotion is allowed.
        hits = [make_hit('umb-a', .90, 'umbrella', entity='e-a'),
                make_hit('umb-b', .50, 'umbrella', entity='e-b'),
                make_hit('tex-a', .45, 'textile', entity='e-c')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'umb-b'])
        audit = out['verification']['diversity']
        self.assertEqual(audit['promoted'], [])
        self.assertEqual(audit['passed_over'], [])
        self.assertEqual(audit['peer_gap'], .40)

    def test_promotion_never_reorders_cards_by_score(self):
        # Even with a promoted backup, output stays in descending natural score order.
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('tex-a', .78, 'textile', entity='e-b'),
                make_hit('umb-b', .72, 'umbrella', entity='e-c')]
        out = self.choose(hits, limit=2)
        scores = [item['score'] for item in out['items']]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'tex-a'])

    def test_only_other_group_leaders_are_promotable(self):
        # A third umbrella card must not consume the cross-group reserve.
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .72, 'umbrella', entity='e-b'),
                make_hit('umb-c', .68, 'umbrella', entity='e-c'),
                make_hit('tex-a', .60, 'textile', entity='e-d')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'tex-a'])
        self.assertEqual(out['verification']['diversity']['promoted'], ['tex-a'])

    def test_no_second_group_means_natural_order(self):
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .70, 'umbrella', entity='e-b')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'umb-b'])
        audit = out['verification']['diversity']
        self.assertEqual(audit['promoted'], [])
        # The peer gap is still measured even though no other-group candidate can use it.
        self.assertEqual(audit['peer_gap'], .10)

    def test_single_leader_leaves_gap_unmeasured(self):
        out = self.choose([make_hit('umb-a', .80, 'umbrella', entity='e-a')], limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a'])
        self.assertIsNone(out['verification']['diversity']['peer_gap'])

    def test_below_floor_candidates_are_never_promoted(self):
        # Score 0.05 is under the 0.08 floor: no amount of group need can rescue it.
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .70, 'umbrella', entity='e-b'),
                make_hit('tex-low', .05, 'textile', entity='e-c')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'umb-b'])
        self.assertEqual(out['below_floor'], 1)
        self.assertNotIn('tex-low', [item['key'] for item in out['items']])

    def test_ranking_is_deterministic_across_input_permutations(self):
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .70, 'umbrella', entity='e-b'),
                make_hit('tex-a', .60, 'textile', entity='e-c')]
        first = self.choose(list(reversed(hits)))
        second = self.choose(list(hits))
        self.assertEqual([item['key'] for item in first['items']],
                         [item['key'] for item in second['items']])

    def test_tie_breaks_are_stable_on_revision_then_key(self):
        # Equal scores fall back to higher revision, then lexicographic key, never dict order.
        hits = [make_hit('umb-z', .70, 'umbrella', revision=1, entity='e-z'),
                make_hit('umb-a', .70, 'umbrella', revision=2, entity='e-a')]
        out = self.choose(hits, limit=2)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'umb-z'])

    def test_reserve_disabled_reproduces_pure_rank_order(self):
        hits = [make_hit('umb-a', .80, 'umbrella', entity='e-a'),
                make_hit('umb-b', .70, 'umbrella', entity='e-b'),
                make_hit('tex-a', .60, 'textile', entity='e-c')]
        out = self.choose(hits, limit=2, reserve_slots=0)
        self.assertEqual([item['key'] for item in out['items']], ['umb-a', 'umb-b'])
        self.assertEqual(out['verification']['diversity']['reserve_capacity'], 0)

    def test_unit_helpers_agree_on_protection_gap(self):
        leaders = distinct([make_hit('a', .9, 'umbrella', entity='a'),
                            make_hit('b', .55, 'umbrella', entity='b'),
                            make_hit('c', .5, 'textile', entity='c')], 'entity', 20)
        chosen, audit = diverse_slots(leaders, 2, rule())
        self.assertEqual(audit['peer_gap'], .35)
        self.assertEqual([item[1].key for item in chosen], ['a', 'b'])


class TestHoldReAdjudication(Base):
    """A pending verification (hold/removal/revision) changes the epoch, so cached decisions,
    the front row and the gap review are all recomputed from the new visible set."""

    ALIAS = {'展厅小梅门伞': '梅厅雨伞'}
    # supports/value chosen so the two umbrella leaders stay within the 0.25 protection gap.
    PROOF = {'umb-a': (12, .97), 'umb-b': (6, .71), 'tex-a': (3, .60)}

    def _row(self, key, group, *, revision=1, supports=None, value=None):
        supports, value = (supports, value) if supports is not None else self.PROOF[key]
        return record(SAMPLE | {'key': key, 'group': group, 'revision': revision,
                                'title': '梅厅雨伞失物登记', 'body': SAMPLE['body'],
                                'tags': ['梅厅雨伞', '雨具'],
                                'attributes': {'entity': key, 'proof': {
                                    'observed_at': 11970, 'value': value,
                                    'method': 'manual', 'supports': supports}}})

    def _catalog_with_groups(self):
        recs = [self._row('umb-a', 'umbrella'), self._row('umb-b', 'umbrella'),
                self._row('tex-a', 'textile')]
        policy = {'aliases': self.ALIAS,
                  'selection': {'floor': .08, 'request_cap': 15,
                                'reserve_slots': 1, 'reserve_gap': .25, 'minimum': .1}}
        self.desk.catalog.promote({'expected_epoch': 0, 'records': recs, 'policy': policy})
        return asdict(replace(Request.parse(QUERY), limit=2))

    def test_holding_protected_runner_recomputes_gap_and_promotion_audit(self):
        body = self._catalog_with_groups()
        before = self.desk.find(body | {'request_id': 'shift-1'})
        self.assertEqual([item['key'] for item in before['items']], ['umb-a', 'tex-a'])
        audit_before = before['verification']['diversity']
        self.assertEqual(audit_before['promoted'], ['tex-a'])
        self.assertEqual(audit_before['passed_over'], ['umb-b'])
        self.assertLess(audit_before['peer_gap'], .25)

        epoch = self.desk.status()['epoch']
        self.desk.catalog.hold({'expected_epoch': epoch, 'key': 'umb-b', 'revision': 1,
                                'blocked': True, 'reason': '等待交接确认'})

        after = self.desk.find(body | {'request_id': 'shift-2'})
        # umb-b is now excluded by the live hold. Only one umbrella leader remains, so no real
        # top-two gap exists and nothing can be promoted into a cross-group backup slot.
        self.assertEqual([item['key'] for item in after['items']], ['umb-a', 'tex-a'])
        audit = after['verification']['diversity']
        self.assertIsNone(audit['peer_gap'])
        self.assertEqual(audit['promoted'], [])
        self.assertEqual(audit['passed_over'], [])
        self.assertEqual(audit['protected_group'], 'umbrella')
        self.assertEqual(after['epoch'], epoch + 1)
        # A hold advances the epoch (not the content digest) and surfaces as a live-hold filter.
        self.assertEqual(after['digest'], before['digest'])
        self.assertEqual(after['filtered'].get('LIVE_HOLD'), 1)
        self.assertNotEqual(audit, audit_before)

    def test_revision_that_widens_gap_clears_promotion(self):
        body = self._catalog_with_groups()
        before = self.desk.find(body | {'request_id': 'r1'})
        self.assertLess(before['verification']['diversity']['peer_gap'], .25)
        self.assertEqual(before['verification']['diversity']['promoted'], ['tex-a'])

        epoch = self.desk.status()['epoch']
        # A stronger proof lifts the protected leader so the real top-two gap crosses the line.
        bumped = self._row('umb-a', 'umbrella', revision=2, supports=40, value=.99)
        self.desk.catalog.promote({'expected_epoch': epoch, 'records': [bumped]})
        after = self.desk.find(body | {'request_id': 'r2'})
        audit = after['verification']['diversity']
        self.assertGreaterEqual(audit['peer_gap'], .25)
        self.assertEqual(audit['promoted'], [])
        self.assertEqual([item['key'] for item in after['items']], ['umb-a', 'umb-b'])
        self.assertEqual(after['epoch'], epoch + 1)

    def test_same_request_replays_inside_epoch_but_reevaluates_after_epoch_change(self):
        body = self._catalog_with_groups() | {'request_id': 'stable'}
        first = self.desk.find(body)
        self.assertEqual(self.desk.find(body), first)
        epoch = self.desk.status()['epoch']
        self.desk.catalog.hold({'expected_epoch': epoch, 'key': 'umb-b', 'revision': 1,
                                'blocked': True, 'reason': 'pending'})
        later = self.desk.find(body)
        self.assertEqual(later['epoch'], epoch + 1)
        self.assertNotEqual(later['verification'], first['verification'])
