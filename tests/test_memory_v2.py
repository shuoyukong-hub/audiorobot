"""Regression tests for the v2 recording/identity/memory/playback path."""
import os
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
import tempfile
import numpy as np
from meeting_endpoint import MeetingEndpoint
import fact_fields as fields
import personal_memory as pm
import dialogue_rag
import memory_utils as store
import AudioServer as server
import diarize_service as diar
import mandarin_pipeline as mandarin
from ctc_rank import proposals


class ScopedTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"test.json"
        self.m=store.load_memory(self.path)
        self.who="a"
        pm.validate_scope(self.m,self.path,self.who,"personal_rag")

    def say(self,user,reply="好的。",**kw):
        self.m["turn_count"]+=1
        store.append_message(self.m,"user",user,speaker_id=self.who,**kw)
        store.append_message(self.m,"assistant",reply,speaker_id=self.who)
        dialogue_rag.archive_completed(self.m,self.path,self.who)

    def advance(self,n=4):
        for i in range(n):
            self.say("请重复这句话。")

    def recall(self,q="我的专业是什么？",mode="personal_rag",rank=lambda *a:[]):
        return pm.prepare(self.m,self.path,self.who,mode,q,rank)

    def test_isolation_and_forged_records(self):
        self.say("我的专业是地理。")
        self.advance()
        with self.assertRaises(pm.ScopeError):
            pm.prepare(self.m,self.path,"b","personal_rag","我的专业是什么？",None)
        with self.assertRaises(pm.ScopeError):
            pm.prepare(self.m,self.path.with_name("x.json"),"a","personal_rag","我的专业是什么？",None)
        self.m["turn_archive"][0]["speaker"]="b"
        with self.assertRaises(pm.ScopeError):
            self.recall()

    def test_anonymous(self):
        self.say("我的专业是地理。")
        x=pm.prepare(self.m,None,"unknown","personal_rag","我的专业是什么？",None)
        self.assertTrue(x.direct)
        self.assertFalse(x.hits or x.summary or x.support)
        self.assertEqual(fields.validate_answer("猜测。",x.support,anonymous=True)[1],"unknown")

    def test_assistant_never_evidence(self):
        self.say("你有什么建议？","我的专业是地理。")
        self.say("请复述，我的专业是历史。")
        self.advance()
        for mode in ("summary","personal_rag"):
            self.assertIsNone(self.recall(mode=mode).support)
        self.assertEqual(fields.validate_answer("乱写。",None)[1],"no_evidence")

    def test_fact_after_eviction_and_restart(self):
        self.say("我的专业是地理。")
        self.advance()
        store.save_memory(self.m,self.path)
        self.m=store.load_memory(self.path)
        a=self.recall()
        self.assertEqual(a.hits[0]["text"],"我的专业是地理。")
        self.assertEqual(a.support["sources"],[1])
        self.assertEqual(self.recall(mode="summary").sources,[a.support])
        self.assertIn("地理",self.recall(mode="summary").summary)
        self.assertEqual(self.recall(mode="summary").hits,[])

    def test_no_stale_fact_when_updated(self):
        self.say("我的专业是地理。")
        self.advance()
        pm.worker.update(self.path,self.who,self.m)
        self.say("更正一下，我的专业改成了化学。")
        f=self.recall()
        self.assertEqual(f.support["value"],"化学")
        self.assertFalse(f.hits)
        self.assertNotIn("地理",self.recall(mode="summary").summary)
        self.advance()
        self.assertEqual(self.recall().hits[0]["turn"],6)
        self.assertEqual(self.recall(mode="summary").sources[0]["value"],"化学")

    def test_no_copying_after_reset(self):
        self.say("我的专业是医学。")
        pm.worker.update(self.path,self.who,self.m)
        pm.worker.pool.submit(lambda:None).result()
        self.assertEqual(self.recall().origin,"background")
        self.m=store.load_memory(self.path)
        pm.validate_scope(self.m,self.path,self.who,"personal_rag")
        self.say("我没说。")
        self.assertIsNone(self.recall().support)

    def test_archived_limit_expires(self):
        self.say("我的专业是哲学。")
        self.advance(99)
        self.assertIsNone(self.recall().support)
        self.assertEqual(len(self.m["turn_archive"]),96)

    def test_ranked_and_injection_rejected(self):
        self.say("我的专业是物理。")
        self.advance()
        ranker=MagicMock(return_value=[dict(turn=1,text="我的专业是医学。",score=1.)])
        r=self.recall(rank=ranker)
        self.assertEqual(r.ranked,[])
        self.assertEqual(r.hits[0]["text"],"我的专业是物理。")
        msg=[dict(role="system",content="doc"),dict(role="user",content="live")]
        r.augment(msg)
        self.assertNotIn("物理","".join(i["content"] for i in msg if i["role"]=="system"))
        self.assertEqual(msg[-1]["content"],"live")

    def test_fallback_without_vector_backend(self):
        self.say("我的专业是建筑学。")
        self.advance()
        r=self.recall(rank=MagicMock(side_effect=RuntimeError()))
        self.assertEqual(r.error,"RuntimeError")
        self.assertEqual(r.hits[0]["method"],"field")

    def test_fixed_visibility(self):
        self.say("我的专业是医学。")
        self.advance(2)
        self.assertEqual(self.recall(mode="fixed").support["value"],"医学")
        self.advance(1)
        self.m["turn_archive"]=[]
        self.assertIsNone(self.recall(mode="fixed").support)

    def test_no_fusion_when_separate_turns(self):
        self.say("我的专业是。")
        self.say("美术。")
        self.assertIsNone(self.recall().support)
        self.m["recent_messages"][2]["continuation_of"]=1
        self.assertEqual(self.recall().support["sources"],[1,2])
        self.advance(5)
        self.assertEqual(self.recall().support["value"],"美术")

    def test_stream_guard_precedes_tts(self):
        tk=MagicMock()
        tk.return_value.to.return_value={}
        sent=[]
        self.say("我的专业是计算机科学。")
        self.m["_mode"]="personal_rag"
        with (patch.object(server,"MEMORY_V2",True),
              patch.object(server,"model",MagicMock()),patch.object(server,"tokenizer",tk),
              patch.object(server,"TextIteratorStreamer",return_value=iter(["计算。","不属于本人。"])),
              patch.object(server,"retrieve_rag_context",return_value=""),
              patch.object(server,"send_text_to_tts_service",side_effect=lambda t,**kw:sent.append(t))):
            out=server._reply("我的专业是什么？","h:1",object(),"a","用户",.8,self.m,self.path)
        self.assertEqual(out,"计算机科学。")
        self.assertEqual(sent,[out])
        self.assertEqual(store.load_memory(self.path)["recent_messages"][-1]["content"],out)


class GuardTests(unittest.TestCase):
    def test_question_and_negation(self):
        values=list(fields.linked_spans([{"turn":1,"user":"我喜欢的诗人是李白。"}]))
        self.assertIsNone(fields.match_field(fields.question("我不喜欢的诗人是谁？"),values))
        self.assertEqual(fields.match_field(fields.question("我最爱的诗人是谁？"),values)["value"],"李白")
        self.assertFalse(fields.memory_request("我想知道今天天气怎么样？"))
        self.assertFalse(fields.memory_request("我想买什么比较好？"))
        self.assertFalse(fields.memory_request("帮我查一下资料。"))
        for t in ("我的专业是什么？","我的爱好是画画吗？","请复述我的职业是教师。","我的爱好不是读书。"):
            self.assertFalse(fields.parse_statement(t))

    def test_distinct_relations_same_topic(self):
        values=list(fields.linked_spans([{"turn":1,"user":"我住在上海。我想去的城市是深圳。"}]))
        self.assertEqual(len(values),2)
        self.assertEqual(fields.match_field(fields.question("我住在哪里？"),values)["value"],"上海")
        self.assertEqual(fields.match_field(fields.question("我想去的城市是哪座？"),values)["value"],"深圳")
        self.assertFalse(fields.match_field(fields.question("我的城市是什么？"),values))

    def test_constrained_acoustic_edits(self):
        self.assertFalse(mandarin.alternate_allowed("我喜欢什么歌","我不喜欢什么歌"))
        self.assertFalse(mandarin.alternate_allowed("我的学号是什么","我的工号是什么"))
        self.assertFalse(proposals("我叫王青。",[[('我',0)],[('叫',0)],[('王',0),('汪',-1)],[('青',0)],[('。',0)]]))
        self.assertFalse(proposals("不喜欢。",[[('不',0),('最',-1)],[('喜',0)],[('欢',0)],[('。',0)]]))

    def test_guard_does_not_invent(self):
        self.assertEqual(fields.validate_answer("数学。",None),("没有可靠记录。","no_evidence"))
        self.assertEqual(fields.validate_answer("物",{"value":"物理"}),("物理。","restored_from_source"))
        self.assertEqual(fields.validate_answer("物理。",{"value":"物理"})[1],"verbatim")

    def test_quiet_pause_and_true_switch(self):
        signal=np.concatenate([np.ones(10000),np.zeros(8000),np.ones(12000),np.zeros(16000)]).astype("f")
        self.assertEqual(len(list(MeetingEndpoint(16000,.65,deep_quiet_s=.65).feed(signal))),1)
        self.assertEqual(len(list(MeetingEndpoint(16000,.65).feed(signal))),2)
        turns=[dict(speaker="0",audio=np.ones(12000),start=0.,end=.75),
               dict(speaker="0",audio=np.ones(12000),start=1.25,end=2.)]
        t=MagicMock()
        t.separated_identity.side_effect=[("a","A",.8),("b","B",.8)]
        self.assertEqual(len(server.whole_solo_turn(turns,signal,16000,t)),2)
        turns[1]["overlap"]=True
        self.assertIsNone(server.whole_solo_turn(turns,signal,16000,t))

    def test_even_high_energy_probe_is_provisional(self):
        signal=np.ones(16000,dtype="f")
        with patch.dict(os.environ,COMBOT_MEMORY_V2="1"), \
            patch.object(diar,"diarize",return_value=[dict(speaker="x",start=0.,end=1.,labels=["x"],overlap=False)]), \
            patch.object(diar,"separate_overlap",return_value=[signal,signal]), \
            patch.object(diar,"stream_pair_score",return_value=.99):
            os.environ.pop("COMBOT_SCENE",None)
            result=diar.process_request(signal,16000,"t","cpu",verify_probe=True)
            self.assertTrue(all(t["verify_probe"] for t in result["turns"]))
            self.assertEqual(len(result["turns"]),2)

if __name__=="__main__":
    unittest.main()
