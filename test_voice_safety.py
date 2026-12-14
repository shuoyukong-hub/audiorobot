"""The revised route must require evidence before any private memory use."""
import base64
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from fact_fields import parse_statement, question
import voice_windows as win
import view_review as review


class Windows(unittest.TestCase):
    def setUp(self):
        self.rate=16000
        rng=np.random.RandomState(303)
        self.a,self.b,self.c,self.d=rng.randn(4,self.rate).astype("<f4")
        self.tracker=Mock()
        self.simultaneous=Mock(return_value=True)
        self.log=Mock()

    def group(self,model,*tracks):
        return dict(model=model,detected=True,streams=[
            base64.b64encode(x.tobytes()).decode("ascii") for x in tracks])

    def pick(self,ids,*groups):
        self.tracker.separated_identity.side_effect=[
            (s,s,.49) if isinstance(s,str) else s for s in ids]
        return win.choose(groups,self.tracker,self.rate,self.rate,self.simultaneous,self.log)

    def test_two_voice_confirmation(self):
        rows=self.pick("ab",self.group("two",self.a,self.b*.0001))
        self.assertEqual(len(rows),2)
        self.assertEqual([r["verified_identity"][0] for r in rows],["a","b"])
        self.assertTrue(all(r["overlap"] for r in rows))

    def test_not_by_elimination(self):
        self.assertIsNone(self.pick(["a","unknown"],self.group("two",self.a,self.b)))
        self.assertIsNone(self.pick(["a","a"],self.group("two",self.a,self.b)))

    def test_silent_padding_insufficient(self):
        self.simultaneous.return_value=False
        self.assertIsNone(self.pick([],self.group("three",self.a,self.b,self.c)))
        self.assertFalse(self.tracker.separated_identity.called)

    def test_acoustic_identity_conflict(self):
        self.assertIsNone(self.pick("abcb",self.group("two",self.a,self.b),
                                   self.group("second",-np.roll(self.a,110),self.b)))
        self.assertEqual(self.log.call_args.kwargs["conflicted"],2)

    def test_two_pairs_alone_no_triple(self):
        rows=self.pick("abac",self.group("two",self.a,self.b),
                       self.group("other",self.a,self.c))
        self.assertEqual(len(rows),2)

    def test_compatible_cross_model_tracks(self):
        rows=self.pick(["a","b","unknown","a","c"],self.group("three",self.a,self.b,self.d),
                       self.group("two",self.a,self.c))
        self.assertEqual([r["verified_identity"][0] for r in rows],["a","b","c"])

    def test_one_uncertain_cross_model_track(self):
        rows=self.pick(["a","b",None,"a",("c","c",.29)],self.group("three",self.a,self.b,self.d),
                       self.group("two",self.a,self.c))
        self.assertLessEqual(len(rows or []),2)

    def test_prefer_consistent_triple(self):
        rows=self.pick("ababc",self.group("two",self.a,self.b),
                       self.group("three",self.a,self.b,self.c))
        self.assertEqual([r["separation_model"] for r in rows],["three"]*3)

    def test_nan_rejected(self):
        self.a[0]=np.nan
        self.assertIsNone(self.pick([],self.group("m",self.a,self.b)))

    def test_valid_ecapa_profiles_only(self):
        def row(sid,n,d):return SimpleNamespace(speaker_id=sid,hit_count=n,centroid=d)
        valid=np.ones(192)
        tracker=SimpleNamespace(profiles=[row("a",2,valid),row("a",3,valid),
            row("b",1,valid),row("c",2,valid[:3]),row("d",2,valid*np.nan)],
            lock=threading.RLock())
        self.assertEqual(win.eligible_count(tracker),1)
        tracker.registry=Mock()
        tracker.registry.get_speakers.return_value=[
            dict(speaker_id="e",embedding=valid.tolist()),dict(speaker_id="a",embedding=valid)]
        self.assertEqual(win.eligible_count(tracker),2)


class SoloChecks(unittest.TestCase):
    def setUp(self):
        self.q=np.array([1.,0.])
        self.full=np.array([.47,.10])
        self.tracker=SimpleNamespace(sample_rate=16000,lock=threading.RLock(),
            profiles=[SimpleNamespace(speaker_id=c,role_name=c,centroid=v,hit_count=3)
                      for c,v in zip("ab",np.eye(2))],
            session_voice_examples={"a":[np.array([.52,.8]),np.array([.44,.9])],
                                    "b":[np.array([.24,.96]),np.array([.22,.91])]})
        self.network=Mock(return_value=self.q)

    def result(self,view=None):
        return win.short_confirm(self.tracker,np.zeros(18000),self.full,
                                 self.full if view is None else view,self.network)

    def test_independent_support_without_mutation(self):
        self.assertEqual(self.result(),("a","a",.44))
        self.assertEqual(self.tracker.profiles[0].hit_count,3)
        self.assertEqual(len(self.tracker.session_voice_examples["a"]),2)

    def test_both_views_must_agree(self):
        self.assertIsNone(self.result(self.full[::-1]))
        self.assertFalse(self.network.called)

    def test_no_replayed_duplicate_support(self):
        rows=self.tracker.session_voice_examples["a"]
        rows[1]=rows[0].copy()
        self.assertIsNone(self.result())

    def test_no_single_or_missing_competitor(self):
        self.tracker.session_voice_examples["b"].pop()
        self.assertIsNone(self.result())
        del self.tracker.session_voice_examples["b"]
        self.assertIsNone(self.result())

    def test_nearby_competitor(self):
        self.tracker.session_voice_examples["b"][1][0]=.32
        self.assertIsNone(self.result())

    def test_malformed_evidence(self):
        self.tracker.session_voice_examples["a"][1][0]=np.nan
        self.assertIsNone(self.result())


def sample(text,score=-.52):
    return {"text":text,"tokens":[[(text[0],score),("我",-1.36)]]}


class Reframing(unittest.TestCase):
    def test_two_concordant_views(self):
        raw=sample("握收藏的画是山水。")
        new=sample("我收藏的画是山水。")
        self.assertTrue(review.needs_review(raw["text"],raw["tokens"]))
        self.assertIs(review.select(raw,new,new)[0],new)
        self.assertIs(review.select(raw,new,raw)[0],raw)

    def test_no_subject_invention(self):
        raw=sample("他收藏的画是什么？")
        new=sample("我收藏的画是什么？")
        self.assertIs(review.select(raw,new,new)[0],raw)
        self.assertFalse(review.needs_review(raw["text"],raw["tokens"]))
        raw=sample("握收藏的画是什么？",-.01)
        self.assertIs(review.select(raw,new,new)[0],raw)

    def test_do_not_change_person_or_value(self):
        for word,newword in [
            ("我喜欢的动物是绵羊。","我喜欢的动物是山羊。"),
            ("我带的钥匙是三把。","我带的钥匙是两把。"),
            ("我今天去看你吗？","我今天去看谁吗？"),
            ("沃的学号是什么？","我的学号是什么？"),
            ("我叫张平。","我叫张萍。"),
            ("我养的宠物是什么？","我养的动物是什么？")]:
            raw,new=sample(word),sample(newword)
            self.assertIs(review.select(raw,new,new)[0],raw)

    def test_ambiguous_polarity_always_clarify(self):
        raw,new=sample("不爱看的书是什么？"),sample("我爱看的书是什么？")
        self.assertEqual(review.select(raw,new,new),(raw,"clarify_polarity"))
        self.assertEqual(review.select(new,raw,raw),(new,"clarify_polarity"))
        other=sample("我不喜欢的书是什么？")
        self.assertEqual(review.select(other,new,new),(other,"keep"))

    def test_do_not_overwrite_a_declarative_statement(self):
        raw,new=sample("我的专业是历史。"),sample("我的专业是什么？")
        self.assertIs(review.select(raw,new,new)[0],raw)

    def test_restore_question_not_value(self):
        raw,new=sample("我最近在意学什么？"),sample("我最近在学什么？")
        self.assertEqual(review.select(raw,new,new)[1],"corroborated_question")

    def test_still_is_not_an_alternative(self):
        self.assertEqual(parse_statement("我准备去的国家还是埃及。"),(question("我打算去哪个国家？"),"埃及"))
        self.assertIsNone(parse_statement("我准备去的国家是埃及还是法国。"))
        self.assertIsNone(parse_statement("我准备去的国家还是法国吗？"))
        self.assertIsNone(parse_statement("我收藏的钢笔是那支。"))


class Integration(unittest.TestCase):
    def test_uncertain_polarity_skips_private_context(self):
        import AudioServer as s
        with patch.object(s,"MEMORY_V2",True),patch.object(s,"load_memory") as load, \
                patch.object(s,"_reply") as reply,patch.object(s,"save_memory") as save, \
                patch.object(s.voice_context,"clarify_polarity",True,create=True):
            s.process_conversation_streaming("不喜欢的运动是什么？","127.0.0.1:101",None,"a","a",.9)
            self.assertFalse(load.called or save.called)
            self.assertIsNone(reply.call_args.args[-1])
            self.assertFalse(reply.call_args.args[-2]["recent_messages"])


if __name__=="__main__":unittest.main()
