"""CPU preview has no side effects on the committed endpoint or on memory."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock
import os
import numpy as np
from meeting_endpoint import MeetingEndpoint
from preview_asr import Preview
from mandarin_pipeline import transcribe
import threading
from tts_service import configure_stream


class PreviewChecks(unittest.TestCase):
    def setUp(self):
        self.mock=MagicMock()
        self.mock.transcribe.return_value=dict(text="语音内容。",tokens=[],elapsed_ms=1.)
        self.p=Preview(self.mock)
        self.addCleanup(self.p.close)
        self.ep=MeetingEndpoint(16000,.65,deep_quiet_s=.65)
        self.wave=np.tile(np.r_[np.zeros(480),np.full(1120,.12)],10).astype("f")
        self.short=np.zeros(7200,dtype="f")
        self.finish=np.zeros(16000,dtype="f")

    def add(self,w):
        out=list(self.ep.feed(w))
        self.p.update(self.ep)
        return out

    def packet(self):
        self.add(self.wave)
        self.add(self.short)
        self.p.last.result(timeout=3)
        (start,body),=self.ep.feed(self.finish)
        t=self.p.take(start,body)
        self.assertIsNotNone(t)
        return t,body

    def test_exact_bytes_only(self):
        t,body=self.packet()
        self.assertTrue(t.resolve(body))
        wrong=body.copy()
        wrong[0]+=.001
        self.assertFalse(t.resolve(wrong))
        self.assertFalse(t.resolve(body[:-1]))

    def test_continuation_drops_premature_preview(self):
        self.add(self.wave)
        self.add(self.short)
        self.p.last.result(timeout=3)
        self.add(-self.wave)
        self.assertIsNone(self.p.ticket)
        self.add(self.short)
        self.p.last.result(timeout=3)
        (start,body),=self.ep.feed(self.finish)
        self.assertTrue(self.p.take(start,body).resolve(body))
        self.assertEqual(self.p.discarded,1)
        self.assertEqual(self.p.count,2)
        self.assertGreater(len(body),len(self.wave)*2)

    def test_no_result_on_decoder_exception(self):
        self.mock.transcribe.side_effect=ValueError("test")
        self.add(self.wave)
        self.add(self.short)
        self.assertIsInstance(self.p.last.exception(timeout=3),ValueError)
        (start,body),=self.ep.feed(self.finish)
        self.assertFalse(self.p.take(start,body).resolve(body))

    def test_avoid_duplicate_asr(self):
        t,body=self.packet()
        task=SimpleNamespace(audio=body,preview=t,verified_identity=None)
        text,info=transcribe(task,self.mock,None,None,None,threading.Lock())
        self.assertTrue(info["preview_used"])
        self.assertEqual(text,"语音内容。")
        self.mock.transcribe.assert_called_once()
        task.audio=-body
        _,again=transcribe(task,self.mock,None,None,None,threading.Lock())
        self.assertFalse(again["preview_used"])
        self.assertEqual(self.mock.transcribe.call_count,2)

    def test_hop_without_overlap_change(self):
        model=SimpleNamespace(model=SimpleNamespace(flow=SimpleNamespace(input_frame_rate=50),
                              token_min_hop_len=100,token_overlap_len=20))
        with patch.dict(os.environ,COMBOT_TTS_FIRST_HOP_MS="720"):
            configure_stream(model)
            self.assertEqual(model.model.token_min_hop_len,36)
            self.assertEqual(model.model.token_overlap_len,20)
