import hashlib
import json
import unittest

import numpy as np
from scipy.signal import chirp

from audit_ppg_v5 import OUT, V4
from iforest_v2_core import compact_features
from personal_features_v4 import history_features
from pulse_cleaning_v3 import clean_segments, metrics
from pulse_cleaning_v5 import choose, evidence
from window_features_v5 import acceptable, compact_observed, personal_observed, stream_observed


class PPGWindowTests(unittest.TestCase):
    def test_full_window_preserves_v4_features(self):
        rates=np.array([83.,81.,77.,74.,70.,65.]);valid=np.ones(6,bool)
        np.testing.assert_allclose(compact_observed(rates,valid,80.,3.),compact_features(rates,80.,3.),atol=1e-12)
        t=np.arange(5.,405.,5.);x=np.full(len(t),80.);q=np.ones(len(t),bool);c=np.full(len(t),'low')
        new,ref=personal_observed((t,x,q,c),330.,rates,valid,'low')
        old,_=history_features(t,x,q,c,330.,rates,'low')
        np.testing.assert_allclose(new,old['personal_compact'],atol=1e-12)

    def test_missing_earlier_pulse_is_never_used_or_filled(self):
        rates=np.array([83.,81.,np.nan,74.,70.,65.]);valid=np.isfinite(rates)
        result=compact_observed(rates,valid,80.,3.)
        self.assertAlmostEqual(result[0],(67.5-80)/3)
        self.assertAlmostEqual(result[3],(67.5-82)/3)
        rates[2]=99999.
        np.testing.assert_array_equal(result,compact_observed(rates,valid,80.,3.))
        rates[0]=np.nan;valid[0]=False
        self.assertFalse(acceptable(rates,valid))
        with self.assertRaises(ValueError):compact_observed(rates,valid,80.,3.)

    def test_latest_ten_seconds_must_be_observed(self):
        rates=np.full(6,70.);valid=np.ones(6,bool)
        for index in [4,5]:
            test=valid.copy();test[index]=False
            self.assertFalse(acceptable(rates,test))

    def test_partial_history_remains_causal(self):
        t=np.arange(5.,405.,5.);x=np.full(len(t),80.);q=np.ones(len(t),bool);c=np.full(len(t),'low')
        rates=np.array([75.,np.nan,70.,68.,65.,60.]);valid=np.isfinite(rates)
        a,_=personal_observed((t,x,q,c),330.,rates,valid,'low')
        x[t>300]=9999.
        b,_=personal_observed((t,x,q,c),330.,rates,valid,'low')
        np.testing.assert_array_equal(a,b)
        c[:]='moderate'
        self.assertIsNone(personal_observed((t,x,q,c),330.,rates,valid,'low')[0])

    def test_gap_resets_partial_window_and_invalid_never_updates_profile(self):
        priors={'low':dict(mean_bpm=70.,scale_bpm=10.)}
        rows=[dict(end_seconds=e,context='low',rate_bpm=70. if e!=15 else np.nan,valid=e!=15)
              for e in [5,10,15,20,25,30,40,45,50,55,60,65]]
        result=list(stream_observed(rows,priors))
        self.assertEqual([r[0]['end_seconds'] for r in result if r[1] is not None],[30,65])

    def test_ambiguous_rescue_and_motion_veto_reject(self):
        ev=dict(base_valid=False,base_rate=np.nan,rescues=[dict(kind='long',rate=60.,quality=1.),dict(kind='secondary',rate=120.,quality=2.)])
        self.assertFalse(choose(ev,'combined')[1])
        fs=128;t=np.arange(fs*10)/fs;signal=np.sin(2*np.pi*t)
        result=evidence(t,signal,5,10,fs,dict(valid=False,rate_bpm=np.nan),.9,.1)
        self.assertTrue(result['motion_veto']);self.assertEqual(result['rescues'],[])

    def test_slow_and_falling_pulses_are_retained(self):
        fs=128;t=np.arange(fs*35)/fs
        for raw in [np.sin(2*np.pi*35/60*t),chirp(t,f0=100/60,f1=45/60,t1=35)]:
            signal=clean_segments(raw,np.zeros(len(t),int),fs)
            a,b=np.searchsorted(t,[25,35]);old=metrics(t[a:b],signal[a:b],30,35,fs)
            ev=evidence(t[a:b],signal[a:b],30,35,fs,dict(valid=True,rate_bpm=old['rate_bpm']),0.,0.)
            rate,valid,_=choose(ev,'combined')
            self.assertTrue(valid);self.assertEqual(rate,old['rate_bpm'])


@unittest.skipUnless((OUT/'report.json').exists(),'Completed V5 experiment required')
class PreparedPPGTests(unittest.TestCase):
    def test_complete_window_vectors_match_v4_on_same_recording_history(self):
        from train_ppg_v5 import load_split
        from train_personal_v4 import load_split as load_old
        for split in ['train','val','test']:
            data,rows=load_split(split);old,original=load_old(split)
            lookup={(r['source_file'],float(r['end_seconds'])):r for r in rows}
            for r in original:
                if not r['scorable']:continue
                new=lookup[r['source_file'],float(r['end_seconds'])]
                self.assertTrue(new['scorable'])
                np.testing.assert_allclose(data['base'][new['vector_index']],old['base'][r['vector_index']],atol=1e-11)
                if r['history_ready']:
                    self.assertTrue(new['history_ready'])
                    np.testing.assert_allclose(data['personal_compact'][new['advanced_index']],old['personal_compact'][r['advanced_index']],atol=1e-11)

    def test_model_copy_and_data_hashes_match_report(self):
        import joblib
        from create_ppg_samples import ROOT
        report=json.loads((OUT/'report.json').read_text())
        path=OUT/'models/isolation_forest.joblib'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest,report['model_sha256'])
        self.assertEqual(digest,hashlib.sha256((ROOT/'model/artifacts/v5/isolation_forest.joblib').read_bytes()).hexdigest())
        model=joblib.load(path)
        for relative,expected in model['data_fingerprints'].items():
            self.assertEqual(hashlib.sha256((OUT/'splits'/relative).read_bytes()).hexdigest(),expected)
        for name,expected in model['protocol_sha256'].items():
            self.assertEqual(hashlib.sha256((OUT/name).read_bytes()).hexdigest(),expected)

    def test_participants_disjoint_and_current_evidence_safe(self):
        from train_ppg_v5 import load_split
        people=[]
        for split in ['train','val','test']:
            data,rows=load_split(split)
            self.assertTrue(np.isfinite(data['base']).all());self.assertTrue(np.isfinite(data['personal_compact']).all())
            self.assertTrue(all(r['observed_current_bins']>=5 for r in rows if r['scorable']))
            people.append({r['participant_key'] for r in rows})
        self.assertFalse(people[0]&people[1] or people[0]&people[2] or people[1]&people[2])

    def test_v4_preserved_and_coverage_reported_on_same_cohort(self):
        r=json.loads((OUT/'report.json').read_text())
        protocol=json.loads((OUT/'protocol.json').read_text())
        self.assertEqual(hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest(),protocol['baseline_sha256'])
        self.assertEqual(r['normal_test']['attempted'],r['baseline_v4']['normal_test']['attempted'])
        self.assertEqual(r['normal_common']['scorable'],r['baseline_v4']['normal_test']['scorable'])
        self.assertGreater(r['normal_added']['scorable'],0)
        self.assertEqual(r['reserved']['exact']['5']['total'],12)
        self.assertEqual(r['reserved']['class0']['total'],1257)


if __name__=='__main__':unittest.main()
