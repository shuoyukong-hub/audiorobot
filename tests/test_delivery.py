"""Replay actual service result decoding. Protect private scope even on failures."""
import base64
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch,AsyncMock,Mock,MagicMock
import numpy as np
import AudioServer as s
import mandarin_pipeline as mp


def coded(a):
    return base64.b64encode(np.asarray(a,dtype="<f4").tobytes()).decode("ascii")


class WebsocketDiarization(unittest.TestCase):
    def setUp(self):
        self.rate=16000
        self.x=np.random.default_rng(413).normal(size=(3,32000)).astype("f")*.02
        self.tracker=Mock(spec=s.SpeakerTracker)
        self.tracker.short_pair_identity.return_value=None
        self.decoder=Mock()
        self.trace=Mock()
        self.turns=[self.span(0,.6,1),self.span(0,.6,2),self.span(.6,2.)]
        self.data=dict(turns=self.turns,candidates=[])
        self.middle=False

    def span(self,lo,hi,k=0):
        return dict(start=lo,end=hi,speaker="stem"+str(k),overlap=bool(k),separation_applied=bool(k),
                    audio_base64=coded(self.x[k,int(lo*self.rate):int(hi*self.rate)]))

    def insert_short_pair(self):
        self.turns[:]=[self.span(0.,.32),self.span(.32,.75,1),self.span(.32,.75,2),self.span(.75,2.)]
        self.middle=True

    def call(self,voices=None,texts=None,exception=None):
        if voices is None:voices="aaaa?????" if self.middle else "a?aa"
        if texts is None:
            texts=(("收藏","收藏","我","的邮票是什么","我收藏的邮票是什么") if self.middle
                   else ("我打算","我打算","我打算去哪里","去哪里"))
        self.tracker.separated_identity.side_effect=exception or [
            (v,v,.72) if v!="?" else s.voice_windows.UNKNOWN for v in voices]
        self.decoder.transcribe.side_effect=[dict(text=v) for v in texts]
        ws=AsyncMock()
        ws.recv.return_value=json.dumps(self.data)
        manager=MagicMock()
        manager.__aenter__.return_value=ws
        with patch.dict(os.environ,COMBOT_WINDOW_PROBE="1",COMBOT_TRACK_ID="1"), \
                patch.object(s,"MEMORY_V2",True),patch.object(s,"meeting_bank",return_value={}), \
                patch.object(s.voice_windows,"eligible_count",return_value=2), \
                patch.object(s,"mandarin_decoder",self.decoder),patch.object(s,"memory_event",self.trace), \
                patch.object(s.websockets,"connect",return_value=manager):
            got=s.diarize_audio_segments(self.x[0],16000,"integration",tracker=self.tracker)
            self.assertTrue(json.loads(ws.send.await_args_list[0].args[0])["ecapa_only"])
            return got

    def assert_whole(self,got):
        self.assertEqual(len(got),1)
        self.assertFalse(got[0]["overlap"])
        np.testing.assert_array_equal(got[0]["audio"],self.x[0])
        self.assertTrue(self.trace.call_args.kwargs["accepted"])
        self.assertNotIn("verified_identity",got[0])

    def assert_protected(self,got):
        self.assertEqual(len(got),len(self.turns))
        self.assertEqual([r["verified_identity"] for r in got if r["separation_applied"]],
                         [s.voice_windows.UNKNOWN]*2)

    def test_no_unknown_sentinel_in_reconciliation_input(self):
        self.assert_whole(self.call())

    def test_preserve_when_separated_words_disagree(self):
        self.assert_protected(self.call(texts=("我打算","我住在")))

    def test_private_context_unavailable_on_error(self):
        with patch.object(s.voice_windows,"choose",side_effect=TimeoutError()):
            got=self.call()
        self.assert_protected(got)
        self.assertEqual(self.trace.call_args.args[0],"window_unavailable")

    def test_speaker_encoder_failure(self):
        self.assert_protected(self.call(exception=RuntimeError()))

    def test_real_concurrent_voices_have_priority(self):
        self.data["candidates"]=[dict(model="pair",detected=True,streams=list(map(coded,self.x[1:])))]
        got=self.call(voices="ab")
        self.assertEqual([r["verified_identity"][0] for r in got],["a","b"])
        self.assertFalse(self.decoder.transcribe.called)

    def test_incompatible_window_vote_blocks_merge(self):
        self.data["candidates"]=[dict(model="pair",detected=True,streams=list(map(coded,self.x[1:])))]
        self.assert_protected(self.call(voices="b?a?aa"))

    def test_interior_duplicate_with_complete_question(self):
        self.insert_short_pair()
        self.assert_whole(self.call())

    def test_interior_preserve_weak_different_words(self):
        self.insert_short_pair()
        self.assert_protected(self.call(texts=("收藏","想看")))

    def test_interior_preserve_single_syllables(self):
        self.insert_short_pair()
        self.assert_protected(self.call(texts=("想","想")))

    def test_no_reconstruction_for_conflicting_local_voice(self):
        self.insert_short_pair()
        self.assert_protected(self.call(voices="aaaa???b?"))

    def test_no_reconstruction_for_unconfirmed_full_stem(self):
        self.insert_short_pair()
        self.assert_protected(self.call(voices="aa?a"))

    def test_no_reconstruction_for_disputed_polarity(self):
        self.insert_short_pair()
        self.assert_protected(self.call(texts=("不爱","不爱","我","的花是什么","我不爱的花是什么")))

    def test_no_reconstruction_for_extra_word(self):
        self.insert_short_pair()
        self.assert_protected(self.call(texts=("收藏","收藏","我","的邮票是什么","我在收藏的邮票是什么")))


class Tail(unittest.TestCase):
    def setUp(self):
        self.task=SimpleNamespace(audio=np.zeros(28000,dtype="f"),verified_identity=None,overlap=False)
        self.intact="请问，我收藏的邮票是什么？"
        self.original="请问我收藏的邮票是。"

    def asr(self,other,views=(),raw=None):
        whisper=Mock(return_value=other)
        decoder=Mock()
        decoder.transcribe.side_effect=[dict(text=s,tokens=[],elapsed_ms=1) for s in (raw or self.original,*views)]
        result=mp.transcribe(self.task,decoder,whisper,None,None,None)
        return result

    def test_other_network_must_agree_on_exact_predicate(self):
        out,d=self.asr(self.intact)
        self.assertEqual(out,"我收藏的邮票是什么？")
        self.assertEqual(d["review"],"corroborated_tail")

    def test_reframe_recovery(self):
        out,d=self.asr("",(self.intact,self.intact))
        self.assertEqual(out,"我收藏的邮票是什么？")
        self.assertEqual(d["engine"],"sensevoice+review")

    def test_ordinary_pause_and_negation_never_guessed(self):
        for text in ("我的书是。","请问我的书是红色。","请问我不喜欢的书是。","请问我的名字是。",
                     "请问我妈妈的名字是。","请问我的书是？","请问我的房间编号是。","请问我改成的车是。"):
            self.assertIsNone(mp.clipped_question(text))

    def test_no_invention(self):
        for other in ("我收藏的钢笔是什么？","我不收藏的邮票是什么？","我收藏的邮票是红色。",""):
            out,d=self.asr(other,(self.intact,self.original))
            self.assertEqual(out,self.original)
            self.assertEqual(d["clarification"],"unclear_tail")

    def test_overlap_without_subject_can_never_authorize_personal_recall(self):
        self.task.overlap=True
        raw="爱吃的点心是什么？"
        self.assertEqual(self.asr(None,raw=raw)[1]["clarification"],"clipped_overlap")
        for text in ("我爱吃的点心是什么？","如何做喜欢的点心？","请推荐好吃的点心。","天气怎么样？"):
            self.assertFalse(mp.clipped_overlap(self.task,text))
        self.task.overlap=False
        self.assertFalse(mp.clipped_overlap(self.task,raw))

    def test_deny_both_private_read_and_write(self):
        with patch.object(s,"MEMORY_V2",True),patch.object(s,"load_memory") as load, \
                patch.object(s,"_reply") as reply,patch.object(s,"save_memory") as save, \
                patch.object(s.voice_context,"clarification","unclear_tail",create=True):
            s.process_conversation_streaming(self.original,"127.0.0.1:101",None,"a","a",.9)
            self.assertFalse(load.called or save.called)
            self.assertIsNone(reply.call_args.args[-1])
            self.assertFalse(reply.call_args.args[-2]["recent_messages"])


if __name__=="__main__":unittest.main()
