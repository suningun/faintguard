import unittest

import numpy as np

from diagnose_recent_reference import reference_score


class RecentReferenceTests(unittest.TestCase):
    def test_current_window_and_future_are_excluded_from_anchor(self):
        time=np.arange(5,405,5,dtype=float)
        rates=np.full(len(time),70.)
        valid=np.ones(len(time),dtype=bool)
        contexts=np.full(len(time),'low')
        original=reference_score(time,rates,valid,contexts,330.,55.)
        rates[time>300]=999.
        changed=reference_score(time,rates,valid,contexts,330.,55.)
        self.assertEqual(original,changed)
        self.assertEqual(changed[0],7.5)

    def test_insufficient_same_context_quality_history_is_unknown(self):
        time=np.arange(5,305,5,dtype=float)
        rates=np.full(len(time),70.)
        valid=np.ones(len(time),dtype=bool)
        contexts=np.full(len(time),'moderate')
        contexts[:11]='low'
        self.assertIsNone(reference_score(time,rates,valid,contexts,330.,55.))


if __name__=='__main__':unittest.main()
