import numpy as np
import unittest
import threading
from unittest.mock import Mock
from types import SimpleNamespace
import residual_voice as rv
import mandarin_pipeline as mp
from meeting_endpoint import MeetingEndpoint
class Regression(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(864).normal(0,.02,(4,25600)).astype("f")
        self.y=sum(self.x[:3])
        self.pool=[dict(v=(sid,sid,.74),x=x,quality=.8,tag=str(i)) for i,(sid,x) in enumerate(zip('abcd',self.x))]
    def test_decoy(self):
        self.assertEqual(''.join(i['v'][0] for i in rv.choose(self.pool,self.y,lambda xs:True)[2]),'abc')
    def test_no_simultaneous(self):
        self.assertIsNone(rv.choose(self.pool,self.y,lambda xs:False))
    def test_two(self):
        self.assertIsNone(rv.choose(self.pool[:2],self.y,lambda xs:True))
    def test_duplicate(self):
        self.pool[1]['v']=self.pool[0]['v']
        self.assertIsNone(rv.choose(self.pool,self.y,lambda xs:True))
    def test_copy_conflicting_id(self):
        self.pool[-1]['x']=-self.x[1]
        self.assertIsNone(rv.choose(self.pool,self.y,lambda xs:True))
    def test_not_just_energy(self):
        self.pool[1]['x']*=.001
        self.assertTrue(rv.choose(self.pool[:3],self.y,lambda xs:True))
    def test_incomplete(self):
        self.assertIsNone(rv.choose(self.pool[:3],self.x[3]+self.y,lambda xs:True))
    def test_length(self):
        self.assertEqual(rv.proposals(self.y[:1000],self.x[:3],None),[])
    def test_failures(self):
        self.assertEqual(rv.proposals(self.y,self.x[:3],lambda x:[x]),[])
        self.assertEqual(rv.proposals(self.y,self.x[:3],lambda x:[x,x*np.nan]),[])
    def test_dual(self):
        eye=np.eye(3)
        tr=SimpleNamespace(profiles=[SimpleNamespace(speaker_id=i,centroid=e,hit_count=3) for i,e in enumerate(eye)],
            lock=threading.Lock(),session_voice_examples={i:[e] for i,e in enumerate(eye)},
            separated_identity=lambda x:(1,'b',.73),_level_embeddings=lambda x:(eye[1],eye[1]))
        self.assertIsNone(rv.evaluate(tr,self.y,lambda x:eye[2])[0])
        self.assertTrue(rv.evaluate(tr,self.y,lambda x:eye[1])[0])
        tr.separated_identity=lambda x:('unknown','',0)
        self.assertIsNone(rv.evaluate(tr,self.y,lambda x:eye[1])[0])
    def test_tail(self):
        u=np.r_[np.zeros(16000),self.x[0],self.x[1,:3200]*.15,np.zeros(16000)].astype('f')
        out=[]
        for flag in (False,True):
            ep=MeetingEndpoint(16000,.65,deep_quiet_s=.65,protect_tail=flag)
            hits=list(ep.feed(u))
            self.assertEqual(len(hits),1)
            out.append(hits[0][1])
        self.assertGreater(len(out[1]),len(out[0]))
        np.testing.assert_array_equal(out[0],out[1][:len(out[0])])
    def test_mixed_speech_and_dc_tail_is_bounded(self):
        # The old cut falls 50 ms INSIDE the speech in this example.
        # Both speech and DC are present, so the recovery may keep both.
        u=np.r_[np.zeros(16000),self.x[0],np.full(4000,.004),np.zeros(16000)].astype('f')
        (pos,a),(pos2,b)=[next(MeetingEndpoint(16000,.65,deep_quiet_s=.65,protect_tail=f).feed(u)) for f in (True,False)]
        self.assertLess(pos2+len(b),16000+len(self.x[0]))
        self.assertGreaterEqual(pos+len(a),16000+len(self.x[0]))
        self.assertLessEqual(pos+len(a),16000+len(self.x[0])+4000+1280)
    def test_guard_does_not_extend_stationary_only_tail(self):
        u=np.r_[np.zeros(16000),self.x[0][:16000],np.full(4000,.004),np.zeros(16000)].astype('f')
        a,b=[next(MeetingEndpoint(16000,.65,deep_quiet_s=.65,protect_tail=f).feed(u))[1] for f in (True,False)]
        self.assertEqual(len(b),16000+1760+1280)
        np.testing.assert_array_equal(a,b)
    def review(self,raw,alt):
        mock=Mock()
        mock.transcribe.return_value=dict(text=alt)
        return mp.refined_question(dict(text=raw),mock,self.x[0],{})['text']
    def test_other_topic(self):
        self.assertEqual(self.review("我的校区在哪里？","我的小区在哪里？"),"我的校区在哪里？")
    def test_polarity(self):
        self.assertEqual(self.review("我不喜欢吃什么？","我最喜欢吃什么？"),"我不喜欢吃什么？")
    def test_particle(self):
        self.assertEqual(self.review("我往箱子里放的什么？","我往箱子里放了什么？"),"我往箱子里放了什么？")
    def test_declaration(self):
        self.assertEqual(self.review("我从抽屉里拿了铅笔。","我从抽屉里拿了什么？"),"我从抽屉里拿了铅笔。")
if __name__=='__main__':unittest.main()
