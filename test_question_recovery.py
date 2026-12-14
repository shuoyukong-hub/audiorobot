"""Regression tests use unrelated words and mock model scores. Never fit a particular answer."""
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock

from mandarin_pipeline import choose_recognition,transcribe
from fact_fields import question,memory_request,parse_statement,validate_answer,elliptical_question
from personal_memory import prepare,validate_scope
import dialogue_rag

class Recovery(unittest.TestCase):
    def setUp(self):
        self.raw="我喜爱的场弟是什么？"
        self.edit="我喜爱的场地是什么？"
        self.other="我喜爱的长笛是什么？"

    def test_explicit_copular_question(self):
        for phrase in ("我的专业是？","我的家乡是?","请问，我收藏的书名是？","我爱吃的点心是？","我家宠物的名字叫？"):
            self.assertTrue(memory_request(phrase),phrase)
            self.assertIsNotNone(question(phrase),phrase)
            self.assertEqual(question(phrase),question(phrase[:-1]+"什么？"))
            self.assertIsNone(parse_statement(phrase))

    def test_do_not_guess_question_after_pause(self):
        for phrase in ("我的院校是","我的院校是。","请记住，我的院校是？","我的院校是北大？","我想买的设备是不是？",
                       "同事的专业是？","我的朋友喜欢的音乐是？","能帮我分析一下吗？","我想知道我的专业是？","我说的是？"):
            self.assertFalse(elliptical_question(phrase),phrase)

    def test_archived_fact_and_less_specific_question(self):
        sid="spk_091"
        store=Path("isolated")/"example.json"
        mem=dict(turn_count=0,recent_messages=[])
        validate_scope(mem,store,sid,"personal_rag")
        for text in ["我的专业是材料科学。","普通对话。","这是新的话题。","我今天要出门。"]:
            mem["recent_messages"].extend([dict(role="user",content=text,speaker_id=sid),
                                           dict(role="assistant",content="很好。",speaker_id=sid)])
            mem["turn_count"]+=1
            dialogue_rag.archive_completed(mem,store,sid)
        ctx=prepare(mem,store,sid,"personal_rag","我的专业是？",lambda *_:[])
        self.assertTrue(ctx.direct)
        self.assertEqual(ctx.support["value"],"材料科学")
        self.assertEqual(ctx.hits[0]["turn"],1)
        self.assertEqual(validate_answer("汉语言",ctx.support)[0],"材料科学。")
        other=prepare(mem,store,sid,"personal_rag","我的职业是？",lambda *_:[])
        self.assertTrue(other.direct)
        self.assertIsNone(other.support)

    def test_no_semantic_reward_from_lm_edit(self):
        answer,detail=choose_recognition(self.raw,self.edit,self.other,[50,37,39])
        self.assertEqual(answer,self.other)
        self.assertEqual(detail["second_rule"],"independent_over_lexical_edit")
        self.assertEqual(detail["second_vs_raw"],11)

    def test_reject_low_gain_and_conflict(self):
        for scores in ([41,37,39],[50,29,39],[33,35,47]):
            self.assertEqual(choose_recognition(self.raw,self.edit,self.other,scores)[0],self.edit)

    def test_preserve_negation_reference_and_names(self):
        for phrase in ("我不喜爱的长笛是什么？","他喜爱的长笛是什么？","我的名字是什么？","我喜爱的场地有几号？","我喜爱的长笛是什么时候买的？"):
            self.assertEqual(choose_recognition(self.raw,self.edit,phrase,[80,50,5])[0],self.edit)

    def test_one_unedited_source(self):
        self.assertEqual(choose_recognition(self.raw,self.raw,self.other,[50,50,41])[0],self.other)
        self.assertEqual(choose_recognition(self.raw,self.raw,self.other,[50,50,46])[0],self.raw)

    def test_joint_comparison_called_once(self):
        decoder=MagicMock()
        decoder.transcribe.return_value=dict(text=self.raw,elapsed_ms=121,
                                             tokens=[[["弟",-1.1]]])
        task=SimpleNamespace(audio=[0]*30000,verified_identity="spk_019")
        with patch.dict("os.environ",{"COMBOT_MANDARIN_RESCORING":"1","COMBOT_ASR_SECOND_OPINION":"1"}),\
             patch("ctc_rank.rerank",return_value=(self.edit,{},54)),\
             patch("ctc_rank.nll",return_value=([51,34,36],37)) as nll:
            out,detail=transcribe(task,decoder,lambda *a,**k:self.other,None,None,threading.RLock())
        self.assertEqual(out,self.other)
        self.assertEqual(detail["rescore_tokens"],91)
        self.assertEqual(detail["raw"],self.raw)
        self.assertEqual(nll.call_args.args[0],[self.raw,self.edit,self.other])

if __name__=="__main__":unittest.main()
