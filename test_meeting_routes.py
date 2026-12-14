import base64, unittest
from unittest.mock import patch
import numpy as np
import AudioServer as s
import diarize_service as d

class Routes(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(17).normal(0,.05,(3,16000)).astype('float32')
        self.bank = {k:(k,None,None) for k in 'ABC'}
        self.groups = [dict(model='sepformer-wsj03mix', detected=True, streams=[
            base64.b64encode(v.tobytes()).decode('ascii') for v in self.x])]
    def test_probe_does_not_require_three_diarization_labels(self):
        with patch.object(d,'separate_overlap',side_effect=lambda x,n,*a:self.x[:n]) as f:
            groups=d.meeting_candidates(self.x[0],16000,'cpu',[{'overlap':False}],3)
            self.assertEqual([len(g['streams']) for g in groups],[2,2,3])
    def test_no_probe_on_sequential_or_unregistered(self):
        for turns,n in [([{'overlap':False}]*2,3),([{'overlap':True}],1)]:
            self.assertEqual(d.meeting_candidates(self.x[0],16000,'cpu',turns,n),[])
    def test_silent_duplicate_and_nonconcurrent_channels(self):
        a,b=self.x[:2].copy()
        self.assertFalse(s.simultaneous_streams([a,-a]))
        self.assertFalse(s.simultaneous_streams([a,np.zeros_like(a)]))
        a[8000:]=0;b[:8000]=0
        self.assertFalse(s.simultaneous_streams([a,b]))
    def test_quiet_independent_channel_survives(self):
        self.assertTrue(s.simultaneous_streams([self.x[0],self.x[1]*.001]))
    def test_encoder_conflict_and_close_runner_up_abstain(self):
        for rivals in [(.1,.6),(.36,.37)]:
            self.assertIsNone(s.agreed_voice([(.4,.4,'A'),(*rivals,'B')],self.bank))
    def test_three_distinct_identities_or_abstain(self):
        for ids in ('AAA','ABC'):
            with patch.object(s,'window_voice',side_effect=[(k,k,.4) for k in ids]):
                turns=s.choose_meeting_window(self.groups,self.bank,16000,'test')
                self.assertEqual(bool(turns),ids=='ABC')
    def test_no_inference_by_elimination(self):
        with patch.object(s,'window_voice',side_effect=[('A','A',.5),('B','B',.5),None]), patch.object(d,'stream_pair_score',return_value=.8):
            result=s.choose_meeting_window(self.groups,self.bank,16000,'test')
            self.assertEqual(result[-1]['verified_identity'][0],'unknown')
if __name__=='__main__':unittest.main()
