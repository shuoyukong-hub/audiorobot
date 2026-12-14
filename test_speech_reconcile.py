from unittest import TestCase
from unittest.mock import Mock
import numpy as np
from fact_fields import question,Field,match_field
from speech_reconcile import reconcile,require_words

class Reconciliation(TestCase):
    def setUp(self):
        self.rate=16000
        self.mix=np.linspace(-.2,.2,24000,dtype=np.float32)
        self.pair=[dict(speaker=str(i),start=0.,end=.6,separation_applied=True,
                        overlap=True,audio=self.mix[:9600]*(.1 if i else .9)) for i in range(2)]
        self.follow=dict(speaker="0",start=.6,end=1.5,audio=self.mix[9600:])
        self.turns=[*self.pair,self.follow]
        self.tracker=Mock()
        self.decoder=Mock()
        self.audit=Mock()

    def resolve(self,ids=("a","unknown","a","a"),text=("我刚才","我刚才","我刚才点什么了","点什么了"),short=None):
        self.tracker.separated_identity.side_effect=[(k,k,.68) for k in ids]
        self.tracker.short_pair_identity.return_value=short
        self.decoder.transcribe.side_effect=[dict(text=v) for v in text]
        return reconcile(self.turns,self.mix,self.rate,self.tracker,self.decoder,self.audit)

    def test_adjacent_identical_with_independent_support(self):
        rows=self.resolve()
        self.assertEqual(len(rows),1)
        self.assertIs(rows[0]["audio"],self.mix)
        self.assertFalse(rows[0]["overlap"])
        self.assertTrue(self.audit.call_args.kwargs["accepted"])
    def test_same_transcript_two_voices(self):
        self.assertIsNone(self.resolve(ids=("a","b")))
        self.assertFalse(self.decoder.transcribe.called)
    def test_short_voice_conflicts(self):
        self.assertIsNone(self.resolve(short=("b","B",.73)))
    def test_anchor_is_another_speaker(self):
        self.assertIsNone(self.resolve(ids=("a","unknown","b")))
    def test_full_speaker_unresolved(self):
        self.assertIsNone(self.resolve(ids=("a","unknown","a","unknown")))
    def test_still_keep_distinct_quiet_words(self):
        self.pair[1]["audio"]*=1e-3
        self.assertIsNone(self.resolve(text=("我刚才","我要问你")))
    def test_no_claim_without_sufficient_text(self):
        self.assertIsNone(self.resolve(text=("好","好")))
    def test_unrelated_continuation(self):
        self.assertIsNone(self.resolve(text=("我刚才","我刚才","我刚才点什么了","现在几点")))
    def test_no_anchor(self):
        self.turns=self.pair
        self.assertIsNone(self.resolve())
        self.assertFalse(self.tracker.separated_identity.called)
    def test_three_stems_always_preserved(self):
        self.turns.append(dict(self.pair[0],speaker="extra"))
        self.assertIsNone(self.resolve())
        self.assertFalse(self.tracker.separated_identity.called)
    def test_full_audio_does_not_match(self):
        self.assertIsNone(self.resolve(text=("我刚才","我刚才","这里是哪里")))
    def test_only_punctuation(self):
        for v in ("。","！","……"," ... ","?，","！？","","\n",None):
            self.assertIsNone(require_words(v))
        for v in ("我","A","7","好！","Oui"):
            self.assertEqual(require_words(v),v)
    def test_personal_place(self):
        for phrase in ("我的公司在哪里？","我的公司在哪儿？","我的公司是在哪里？","我的公司在什么地方？"):
            self.assertEqual(question(phrase),Field("","公司"))
        self.assertNotEqual(question("我姐姐的公司在哪里?"),Field("","公司"))
        self.assertIsNone(question("在机场哪里可以办理托运？"))
