import copy
import unittest

import numpy as np

from prepare_personalized import (
    CONFIG, CONTEXTS, MotionContext, PersonalProfile, bin_motion,
    dynamic_motion, learn_priors, replay,
    motion_source,
)


class PersonalizationTests(unittest.TestCase):
    def priors(self):
        return {c: dict(mean_bpm=70., scale_bpm=10.) for c in CONTEXTS}

    def row(self, sample_id, start, rate=72., split="train", person="p1", file="p1.npz"):
        return dict(sample_id=sample_id, start_seconds=start, split=split,
                    participant_key=person, source_file=file,
                    contexts=["low"]*6, ppg_features=np.r_[np.full(6,rate),np.zeros(5)])

    def test_personal_reference_is_read_before_update(self):
        rows = [self.row("one",0), self.row("two",30)]
        result = list(replay(rows,self.priors()))
        np.testing.assert_allclose(result[0][1][:6],72)
        self.assertEqual(result[0][1].shape,(17,))
        import json
        self.assertEqual(json.loads(result[0][2]["eligible_history_seconds"]),[0]*6)
        self.assertEqual(json.loads(result[1][2]["eligible_history_seconds"]),[30]*6)

    def test_future_observations_cannot_change_previous_rows(self):
        first = [self.row("one",0),self.row("two",30)]
        a=list(replay(first,self.priors()))
        b=list(replay(first+[self.row("future",60,rate=180)],self.priors()))
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x[1],y[1])
            self.assertEqual(x[2],y[2])

    def test_other_recordings_do_not_inherit_unknown_chronology(self):
        rows=[self.row("one",0),self.row("two",30,file="session2.npz")]
        result=list(replay(rows,self.priors()))
        self.assertEqual(result[0][2]["eligible_history_seconds"],result[1][2]["eligible_history_seconds"])

    def test_extreme_deviation_freezes_profile(self):
        p=PersonalProfile(self.priors());before=copy.deepcopy(p.state)
        self.assertEqual(p.update(["low"]*6,np.full(6,150),np.full(6,7),np.zeros(5)),[False]*6)
        self.assertEqual(before,p.state)

    def test_priors_ignore_validation_and_test_people(self):
        a=self.row("one",0,rate=70)
        b=self.row("two",0,rate=500,split="test",person="heldout")
        self.assertEqual(learn_priors([a]),learn_priors([a,b]))

    def test_motion_context_and_recovery_are_chronological(self):
        c=MotionContext();rules=dict(low_threshold_g=.05,high_threshold_g=.2)
        self.assertEqual(c.select(0,.01,rules),"low")
        self.assertEqual(c.select(5,.3,rules),"high")
        self.assertEqual(c.select(10,.01,rules),"recovery_early")
        # Unobserved gaps reset recovery; no assumptions about intervening exercise.
        self.assertEqual(c.select(300,.01,rules),"low")

    def test_constant_gravity_is_not_high_motion_and_gaps_are_rejected(self):
        t=np.arange(750)/25
        acc=np.tile([0.,0.,1.],(750,1));valid=np.ones(750,dtype=bool)
        intensity=dynamic_motion(t,acc,valid,25)
        self.assertLess(np.nanmax(intensity),1e-10)
        self.assertIsNotNone(bin_motion(t,intensity,25,0))
        intensity[10]=np.nan
        self.assertIsNone(bin_motion(t,intensity,25,0))

    def test_motion_filter_does_not_use_future_observations(self):
        t=np.arange(1000)/25
        acc=np.column_stack([np.sin(t),np.zeros(len(t)),np.ones(len(t))])
        valid=np.ones(len(t),dtype=bool)
        a=dynamic_motion(t,acc,valid,25)
        acc[750:]=500
        b=dynamic_motion(t,acc,valid,25)
        np.testing.assert_array_equal(a[:750],b[:750])

    def test_galaxy_motion_uses_ppg_clock_origin_and_physical_units(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            root=Path(directory);folder=root/"GalaxyPPG.1/Dataset/P02/GalaxyWatch"
            folder.mkdir(parents=True)
            (folder/"ACC.csv").write_text("dataReceived,timestamp,x,y,z\n999,100040,0,0,9.80665\n999,100080,0,0,9.80665\n")
            record=dict(dataset="galaxyppg",source="GalaxyPPG.1/Dataset/P02/GalaxyWatch/PPG.csv",
                        metadata=dict(time_origin_unix_seconds=100))
            time,acc,valid,fs,_=motion_source(record,root,np.array([0,.04]),np.ones(2,dtype=bool))
            np.testing.assert_allclose(time,[.04,.08])
            np.testing.assert_allclose(acc[:,2],1)
            self.assertEqual(fs,25)
            self.assertTrue(valid.all())


if __name__=="__main__":
    unittest.main()
