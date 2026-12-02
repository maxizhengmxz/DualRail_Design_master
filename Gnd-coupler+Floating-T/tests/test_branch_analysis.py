"""Branch identity fixtures independent of archived circuits and results."""

import unittest

import numpy as np

from branch_analysis import connect, controls, verify_link, winner_change
from studies.branch_report import visible_candidates


def gate(fc, track):
    mean = 5.2 + (fc - 6.7) * .01
    delta, hold, direction = (-.02, 44., -1) if track == 1 else (.02, 52., 1)
    return dict(fc_ghz=fc, fb_ghz=mean, b_differential_ghz=delta, time_ns=hold,
                b_bare_f01_ghz=[mean + delta / 2, mean - delta / 2],
                raw_cz_fidelity=.99 + direction * (fc - 6.7) * .3)


class BranchAnalysisTests(unittest.TestCase):
    def test_switch_keeps_both_bidirectionally_traced_branches(self):
        left = [dict(gate=gate(6.69, i), branch=i) for i in (1, 2)]
        right = [dict(gate=gate(6.71, i)) for i in (2, 1)]
        tolerance, endpoint = np.array([.5, .5, .5]), np.array([.05, .05, .05])

        def project(fc, guess):
            return gate(fc, 1 if guess[1] < 0 else 2)

        def verify(a, b):
            return verify_link(a, b, project, .005, tolerance, endpoint)

        links, next_id = connect(left, right, verify, 3)
        self.assertEqual([r['branch'] for r in right], [2, 1])
        self.assertEqual(next_id, 3)
        self.assertEqual(sum(r['accepted'] for r in links), 2)
        event = winner_change(left, right) | dict(left_ghz=6.69, right_ghz=6.71)
        self.assertEqual(event['status'], 'verified switch')
        rows = [dict(fc_ghz=6.69, candidates=left), dict(fc_ghz=6.71, candidates=right)]
        self.assertEqual(len(visible_candidates(rows, [event], 5)), 4)

    def test_gap_and_ambiguous_links_leave_distinct_labels(self):
        a, b = gate(6.69, 1), gate(6.71, 1)

        def fail_midpoint(fc, guess):
            self.assertEqual(guess[2], controls(a)[2])
            return None if 6.699 <= fc <= 6.701 else gate(fc, 1)

        result = verify_link(a, b, fail_midpoint, .011, [.5] * 3, [.05] * 3)
        self.assertFalse(result['verified'])
        left = [dict(gate=a, branch=1)]
        right = [dict(gate=b)]
        connect(left, right, lambda *_: result, 2)
        self.assertEqual(winner_change(left, right)['status'], 'unresolved continuation')
        right = [dict(gate=b), dict(gate=gate(6.71, 2))]
        trials, _ = connect(left, right, lambda *_: {'verified': True}, 2)
        self.assertFalse(any(t['accepted'] for t in trials))
        self.assertEqual([r['branch'] for r in right], [2, 3])
