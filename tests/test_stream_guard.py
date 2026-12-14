"""Regression tests for the server-to-speech handoff, including a saturated queue."""
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,MagicMock,patch
import numpy as np
from stream_guard import LiveGuard
import mandarin_pipeline as mp
from tts_output import SpeechOutput

class GuardTests(unittest.TestCase):
    def setUp(self):
        self.guard=LiveGuard()

    def speak(self,chunks):
        for chunk in chunks:
            phrase=self.guard.consider(chunk)
            if phrase:self.guard.mark_accepted(phrase)
        return self.guard.text()

    def test_long_repetition_stops_with_one_audible_phrase(self):
        self.assertEqual(self.speak(["用户3：","我选的是那支。"]*21),"我选的是那支。")
        self.assertTrue(self.guard.stopping(None,None))
        self.assertEqual(self.guard.reason,"repeated_clause")

    def test_short_rhetorical_pair_allowed(self):
        self.assertEqual(self.speak(["好，","好，","开始吧。"]),"好，好，开始吧。")
        self.assertFalse(self.guard.stop.is_set())

    def test_role_only(self):
        self.assertEqual(self.speak([" spk_003: ","用户2：","角色一："]),"")
        self.assertEqual(self.guard.reason,"role_loop")

    def test_cycle(self):
        self.speak(["太阳落山了，","明天继续。"]*12)
        self.assertEqual(self.guard.reason,"repeated_cycle")
        self.assertLessEqual(len(self.guard.accepted),3)

    def test_multi_digit_identifier(self):
        self.assertEqual(self.speak(["01234"*4]),"01234"*4)
        self.assertFalse(self.guard.stop.is_set())

    def test_unpunctuated_loop(self):
        self.assertEqual(self.speak(["从前有一座山"*6]),"")
        self.assertTrue(self.guard.stop.is_set())

    def test_context_does_not_cross_utterances(self):
        self.speak(["从前有一座山。"]*2)
        self.assertTrue(self.guard.stop.is_set())
        self.guard=LiveGuard()
        self.assertEqual(self.speak(["从前有一座山。"]),"从前有一座山。")

    def test_profile_fact_different_despite_same_prefix(self):
        self.assertEqual(self.speak(["收到你的请求，","收到你的信了。"]),"收到你的请求，收到你的信了。")

    def test_busy_queue_returns_explicit_failure(self):
        out=object.__new__(SpeechOutput)
        out.stopped=threading.Event()
        out.pending=Mock()
        out.pending.put.side_effect=queue.Full
        self.assertIs(out.submit("一"),False)
        out.pending.put.assert_called_once_with("一",timeout=1.5)

    def test_temporary_backpressure_keeps_sequence(self):
        out=object.__new__(SpeechOutput)
        out.stopped=threading.Event()
        out.pending=queue.Queue(1)
        self.assertIs(out.submit("第一句"),True)
        done=[]
        t=threading.Thread(target=lambda:done.append(out.submit("第二句")))
        t.start()
        self.assertEqual(out.pending.get(timeout=.5),"第一句")
        t.join(1)
        self.assertEqual(done,[True])
        self.assertEqual(out.pending.get(timeout=.5),"第二句")
        out.stopped.set()
        self.assertIs(out.submit("不接受"),False)

class RecognitionChecks(unittest.TestCase):
    def setUp(self):
        self.heard="我选的毛笔是那支。"
        self.question="我选的毛笔是哪支？"
        self.task=SimpleNamespace(audio=np.zeros(27000,dtype="f"),verified_identity=None,overlap=False)

    def check(self,second,a=None,b=None):
        d=Mock()
        d.transcribe.side_effect=[dict(text=text,tokens=[],elapsed_ms=1) for text in
            (self.heard,self.heard,a or self.heard,b or self.heard)]
        return mp.transcribe(self.task,d,Mock(return_value=second),None,None,None)

    def test_classifier_cannot_be_a_stored_value(self):
        self.assertEqual(mp.uncertain_classifier(self.heard),self.question)
        self.assertIsNone(mp.parse_statement(self.heard))

    def test_whisper_requires_every_other_word_to_be_identical(self):
        self.assertEqual(self.check(self.question)[0],self.question)
        text,detail=self.check("我选的钢笔是哪支？")
        self.assertEqual(text,self.heard)
        self.assertEqual(detail["clarification"],"unclear_classifier")

    def test_two_reframings_required(self):
        self.assertEqual(self.check("",self.question,self.question)[0],self.question)
        self.assertEqual(self.check("",self.question)[1]["clarification"],"unclear_classifier")

    def test_no_invented_subject_or_negation(self):
        for text in ("他的书是那本。","我的书不是那本。","我选的书是那本小说。","我说的电话是那个。","我不喜欢的是那本。"):
            self.assertIsNone(mp.uncertain_classifier(text))
        self.assertEqual(self.check("我选的毛笔不是那支。",self.question,self.question)[1]["clarification"],
                         "unclear_classifier")

    def test_missing_subject_in_duplicated_question(self):
        self.assertTrue(mp.clipped_overlap(self.task,"你还记得记得职业是什么吗？"))
        self.assertFalse(mp.clipped_overlap(self.task,"你还记得我的职业是什么吗？"))

class LiveReply(unittest.TestCase):
    def reply(self,chunks,submit=True):
        import AudioServer as api
        tokenizer=MagicMock()
        tokenizer.return_value.to.return_value={}
        state=api.load_memory_empty()
        state["_mode"]="personal_rag"
        with patch.object(api,"MEMORY_V2",True),patch.object(api,"tokenizer",tokenizer), \
             patch.object(api,"model",MagicMock()) as model, \
             patch.object(api,"TextIteratorStreamer",return_value=iter(chunks)), \
             patch.object(api,"retrieve_rag_context",return_value=""), \
             patch.object(api,"memory_event") as events, \
             patch.object(api,"send_text_to_tts_service",return_value=submit) as send:
            result=api._reply("午安。","127.0.0.1:102",object(),"a","甲",.9,state,None)
            self.assertEqual(result,state["recent_messages"][-1]["content"])
            return result,[c.args[0] for c in send.call_args_list],events.call_args_list,model

    def test_chunking_cannot_replay_role_and_answer(self):
        answer,played,events,model=self.reply(["用","户","3：","请再说","一遍。"]*21)
        self.assertEqual(answer,"请再说一遍。")
        self.assertEqual(played,[answer])
        self.assertTrue(any(c.args[0]=="stream_guard" for c in events))
        self.assertTrue(model.generate.call_args.kwargs["stopping_criteria"][0](None,None))

    def test_rejection_does_not_poison_history(self):
        answer,played,events,_=self.reply(["第一段很长。","第二段也很长。"],False)
        self.assertEqual(played,["第一段很长。"])
        self.assertEqual(answer,"本次未能播报。")
        self.assertTrue(any(c.args[0]=="tts_rejected" for c in events))

    def test_normal_answer_persists(self):
        answer,played,events,_=self.reply(["欢迎，","今天还好吗？"])
        self.assertEqual(answer,"欢迎，今天还好吗？")
        self.assertEqual(played,["欢迎，","今天还好吗？"])

if __name__=="__main__":unittest.main()
