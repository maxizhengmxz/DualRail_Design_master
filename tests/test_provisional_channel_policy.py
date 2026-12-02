"""Provisional fast-CZ policy preserves common-coupling requirements."""
import unittest
from core.cz_channel_policy import ChannelSelection, require_selection, selection_from_request

class ProvisionalChannelPolicyTests(unittest.TestCase):
    def record(self, **overrides):
        values=dict(source_logical='10',auxiliary='B20',moved_pair='B',
                    gate_frequency_ghz=4.8,s1=.001,intended_g_mhz=2.5,
                    target_g_mhz=5.,maximum_logical_ratio=.1,
                    score_basis_id='fixed-basis',comparison_id='fixed-circuit')
        return values | overrides

    def test_default_still_rejects_unequal_g(self):
        with self.assertRaises(ValueError):ChannelSelection(**self.record())
        standard = ChannelSelection(**self.record(intended_g_mhz=5.))
        record = standard.to_dict()
        self.assertNotIn('provisional', record)
        self.assertNotIn('extended_score', record)
        self.assertEqual(selection_from_request({'channel_selection': record}), standard)

    def test_extended_common_g_requires_explicit_provisional_flag(self):
        values=self.record(intended_g_mhz=5.,
            selection_rule='minimum_extended_score_at_common_intended_g',extended_score=.002)
        with self.assertRaises(ValueError):
            ChannelSelection(**values)
        selected=ChannelSelection(**(values | dict(provisional=True)))
        self.assertEqual(require_selection(selected.to_dict()),selected)
        request = {'channel_selection': selected.to_dict()}
        with self.assertRaisesRegex(ValueError, 'explicit provisional'):
            selection_from_request(request)
        self.assertEqual(selection_from_request(request | {'provisional_auxiliary_eigenbasis': True}), selected)

if __name__=='__main__':unittest.main()
