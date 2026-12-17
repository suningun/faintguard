import hashlib
import json
import unittest

import numpy as np

from trusted_reference_v6 import CONFIG,FEATURES,TrustedReference,renormalize_v4
from personal_features_v4 import history_features
from iforest_v2_core import compact_features
from prepare_trusted_v6 import OUT,V4


def feed(state,end,rate=70.,score=.3,valid=True,context='low',stable=True):
    return state.step(end,context,rate,valid,score,.6,stable)


def initialized():
    state=TrustedReference()
    for end in range(5,405,5):feed(state,end)
    assert state.reference('low')['ready']
    return state


class TrustedReferenceTests(unittest.TestCase):
    def test_quarantine_cannot_promote_early(self):
        state=TrustedReference()
        for end in range(5,130,5):feed(state,end)
        self.assertEqual(state.stats['accepted_bins'],0)
        feed(state,130)
        self.assertEqual(state.stats['accepted_bins'],1)
        self.assertFalse(state.reference('low')['ready'])

    def test_initialization_requires_twelve_deduplicated_source_bins(self):
        state=TrustedReference()
        for end in range(5,185,5):feed(state,end)
        self.assertEqual(state.stats['accepted_bins'],11)
        feed(state,185)
        self.assertTrue(state.reference('low')['ready'])
        self.assertEqual(state.reference('low')['accepted_bins'],12)
        self.assertEqual(state.reference('low')['center_bpm'],70.)
        self.assertEqual(state.reference('low')['scale_bpm'],2.)
        pending=[row[0] for row in state.pending]
        self.assertEqual(len(pending),len(set(pending)))

    def test_suspicion_is_checked_before_mature_bin_promotion(self):
        state=TrustedReference()
        for end in range(5,130,5):feed(state,end)
        before=len(state.pending)
        result=feed(state,130,score=.7)
        self.assertGreater(before,0)
        self.assertEqual(state.stats['accepted_bins'],0)
        self.assertEqual(len(state.pending),0)
        self.assertEqual(result['update_status'],'frozen_suspicious')

    def test_suspicious_drop_does_not_enter_trusted_reference(self):
        state=initialized();before=state.reference('low')
        for end in range(405,805,5):feed(state,end,rate=45.,score=.7)
        self.assertEqual(state.reference('low'),before)
        self.assertEqual(len(state.pending),0)

    def test_unknown_quality_and_transition_cannot_update(self):
        for kwargs in [dict(valid=False),dict(score=np.nan),dict(stable=False)]:
            state=initialized();before=state.reference('low')
            result=feed(state,405,rate=120.,**kwargs)
            self.assertEqual(state.reference('low'),before)
            self.assertEqual(result['update_status'],'frozen_quality_context_or_unknown_guard')

    def test_resume_requires_thirty_seconds(self):
        state=initialized();feed(state,405,score=.7)
        for end in range(410,440,5):
            self.assertEqual(feed(state,end)['update_status'],'waiting_stable_period')
        self.assertEqual(feed(state,440)['update_status'],'eligible')

    def test_slow_center_and_scale_are_bounded_even_after_deferred_batch(self):
        state=initialized();old=state.reference('low')
        for end in range(405,705,5):
            feed(state,end,rate=120.)
            new=state.reference('low')
            self.assertLessEqual(abs(new['center_bpm']-old['center_bpm']),CONFIG['maximum_center_step_bpm_per_5s']+1e-10)
            self.assertLessEqual(abs(new['scale_bpm']-old['scale_bpm']),CONFIG['maximum_scale_step_bpm_per_5s']+1e-10)
            old=new
        for end in range(705,755,5):feed(state,end,valid=False)
        old=state.reference('low')
        for end in range(755,790,5):feed(state,end,rate=120.)
        new=state.reference('low')
        self.assertLessEqual(abs(new['center_bpm']-old['center_bpm']),.05+1e-10)

    def test_context_isolation_and_gap_reset(self):
        state=initialized();low=state.reference('low')
        for end in range(405,705,5):feed(state,end,rate=90.,context='moderate')
        self.assertEqual(state.reference('low'),low)
        self.assertTrue(state.reference('moderate')['ready'])
        accepted=state.stats['accepted_bins']
        feed(state,720,rate=90.,context='moderate')
        self.assertEqual(state.stats['accepted_bins'],accepted)
        self.assertEqual(len(state.pending),0)
        with self.assertRaises(ValueError):feed(state,720)

    def test_future_observations_do_not_change_prefix_references(self):
        a=TrustedReference();b=TrustedReference()
        for end in range(5,605,5):
            ra=feed(a,end,rate=70. if end<=400 else 40.)
            rb=feed(b,end,rate=70. if end<=400 else 140.)
            if 185<=end<=400:
                self.assertEqual(ra,rb)

    def test_five_renormalized_columns_and_three_observed_fractions(self):
        time=np.arange(5.,405.,5.);values=np.full(len(time),90.);good=np.ones(len(time),bool);context=np.full(len(time),'low')
        rates=np.array([80.,78.,75.,70.,66.,60.])
        native,ref=history_features(time,values,good,context,330.,rates,'low')
        original=native['personal_compact'];new=renormalize_v4(original,ref['anchor_bpm'],ref['scale_bpm'],95.,4.)
        compact=compact_features(rates,95.,4.)
        expected=np.r_[compact[[0,3,6,5]],(np.median(rates[-2:])-90)/4,(np.median(rates[-2:])-90)/4,original[6:]]
        np.testing.assert_allclose(new,expected,atol=1e-12)
        np.testing.assert_array_equal(new[[3,6,7]],original[[3,6,7]])
        self.assertEqual(len(FEATURES),8)
        with self.assertRaises(ValueError):renormalize_v4(original,90.,2.,95.,0.)


@unittest.skipUnless((OUT/'report.json').exists(),'Completed V6 replay required')
class TrustedPreparedTests(unittest.TestCase):
    def test_model_and_data_fingerprints(self):
        import joblib
        from create_ppg_samples import ROOT
        report=json.loads((OUT/'report.json').read_text())
        path=OUT/'models/isolation_forest.joblib';digest=hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest,report['model_sha256'])
        self.assertEqual(digest,hashlib.sha256((ROOT/'model/artifacts/v6/isolation_forest.joblib').read_bytes()).hexdigest())
        model=joblib.load(path)
        self.assertEqual(model['features'],list(FEATURES))
        self.assertEqual(hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),model['protocol_sha256'])
        for relative,expected in model['data_fingerprints'].items():
            self.assertEqual(hashlib.sha256((OUT/'splits'/relative).read_bytes()).hexdigest(),expected)

    def test_observed_fractions_unchanged_and_guard_freezes_below_alert(self):
        from train_trusted_v6 import load_split
        from train_personal_v4 import load_split as original_split
        for split in ['train','val','test']:
            data=load_split(split);old,meta=original_split(split)
            lookup={(p['source_file'],float(p['end_seconds'])):p for p in meta}
            for r in data['rows']:
                if np.isfinite(r['freeze_threshold']):self.assertLess(r['freeze_threshold'],r['v4_threshold'])
                if not r['history_ready']:continue
                native=lookup[r['source_file'],r['end_seconds']]
                np.testing.assert_array_equal(data['X'][r['feature_index'],[3,6,7]],old['personal_compact'][native['advanced_index'],[3,6,7]])

    def test_splits_and_schema(self):
        from train_trusted_v6 import load_split
        people=[]
        for split in ['train','val','test']:
            data=load_split(split)
            self.assertEqual(data['X'].shape[1],8);self.assertTrue(np.isfinite(data['X']).all())
            people.append({r['participant_key'] for r in data['rows']})
        self.assertFalse(people[0]&people[1] or people[0]&people[2] or people[1]&people[2])

    def test_preserved_coverage_models_and_probe_causality(self):
        from prepare_personalized import read_csv
        r=json.loads((OUT/'report.json').read_text())
        self.assertEqual(hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest(),r['protocol']['baseline_v4_sha256'])
        self.assertEqual(r['normal_test']['scorable'],r['baseline_v4']['normal_test']['scorable'])
        self.assertEqual(r['normal_test']['attempted'],r['baseline_v4']['normal_test']['attempted'])
        exact=read_csv(OUT/'tilt_hr_exact_metadata.csv')
        self.assertEqual(len(exact),48)
        for row in exact:
            self.assertIn('heart rate',row['candidate_signals'])
            self.assertLessEqual(float(row['trusted_snapshot_seconds']),float(row['end_seconds']))
        self.assertEqual(r['reserved']['exact']['5']['total'],12)
        self.assertEqual(r['reserved']['class0']['total'],1257)

    def test_fallback_predictions_exactly_match_v4(self):
        from prepare_personalized import read_csv
        rows=read_csv(OUT/'normal_test_scores.csv')
        for r in rows:
            if r['route']=='v4_fallback':
                self.assertEqual(r['flagged'],r['v4_flag'])
                self.assertEqual(float(r['score']),float(r['v4_score']))


if __name__=='__main__':unittest.main()
