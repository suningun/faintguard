import unittest

import numpy as np

from evaluate_tilt_near_event import schedule,update_once
from prepare_personalized import PersonalProfile,CONTEXTS


class NearEventTests(unittest.TestCase):
    def test_exact_offsets_and_grid_are_separate(self):
        marker=1979.510
        ticks,probes=schedule([dict(candidate_seconds=str(marker))])
        self.assertIn(round((marker-5)*200),probes)
        self.assertIn(round((marker-10)*200),probes)
        self.assertTrue(all(t%1000==0 for t in ticks))
        self.assertTrue(all(t<round(marker*200) for t in ticks))
        self.assertNotIn(round((marker-5)*200),ticks)

    def test_overlapping_windows_update_only_new_seconds(self):
        priors={c:dict(mean_bpm=70,scale_bpm=10) for c in CONTEXTS}
        p=PersonalProfile(priors)
        vector=np.r_[np.full(6,70.),np.zeros(5)]
        update_once(p,vector,np.zeros(6),first=True)
        self.assertEqual(p.state['low']['seconds'],30)
        for _ in range(6):update_once(p,vector,np.zeros(6))
        self.assertEqual(p.state['low']['seconds'],60)

    def test_an_earlier_unusual_bin_freezes_latest_update(self):
        priors={c:dict(mean_bpm=70,scale_bpm=10) for c in CONTEXTS}
        p=PersonalProfile(priors)
        vector=np.r_[np.full(6,70.),np.zeros(5)]
        self.assertEqual(update_once(p,vector,np.array([4,0,0,0,0,0.])),0)
        self.assertEqual(p.state['low']['seconds'],0)


if __name__=='__main__':unittest.main()
