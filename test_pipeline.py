"""Offline regression checks. No microphone, downloaded models or listening public ports."""
import json
import os
import queue
import socket
import struct
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from websockets.sync.server import serve
import AudioServer as server
import diarize_service as diar
import memory_utils as mem
from rag_utils import chunk_text
from tts_output import SpeechOutput


class PipelineTests(unittest.TestCase):
    def test_gpu_warmup_falls_back_to_cpu(self):
        fallback = object()
        with patch.object(server, "_open_whisper", side_effect=[RuntimeError("cuBLAS"), fallback]) as create:
            self.assertEqual(server._load_whisper("cuda"), (fallback, "cpu"))
            self.assertEqual([call.args[0] for call in create.call_args_list], ["cuda", "cpu"])

    def test_rag_retries_same_query_and_keeps_cpu_after_gpu_error(self):
        state = dict(rag_initialized=True, rag_enabled=True, rag_device="cuda", rag_embed_model=None,
                     rag_reranker=None, rag_chunks_with_source=[], rag_embeddings=None)
        with (
            patch.multiple(server, **state),
            patch.object(server, "_open_rag", return_value=([], None, 1, 2)) as load,
            patch.object(server, "_search_rag", side_effect=[RuntimeError("CUDA OOM"), "first", "second"]) as search,
        ):
            self.assertEqual(server.retrieve_rag_context("one"), "first")
            self.assertEqual(server.retrieve_rag_context("two"), "second")
            self.assertEqual([c.args[0] for c in search.call_args_list], ["one", "one", "two"])
            self.assertEqual(server.rag_device, "cpu")
            load.assert_called_once_with("cpu")

    def test_rag_gpu_load_failure_publishes_complete_cpu_pair(self):
        state = dict(rag_initialized=False, rag_enabled=False, rag_device=None, rag_embed_model=None,
                     rag_reranker=None, rag_chunks_with_source=[], rag_embeddings=None)
        with (
            patch.multiple(server, **state),
            patch.dict(os.environ, COMBOT_RAG_DEVICE="cuda"),
            patch.object(server, "_open_rag", side_effect=[RuntimeError("CUDA OOM"), ([], None, 1, 2)]) as load,
        ):
            self.assertTrue(server.load_rag_resources())
            self.assertTrue(server.load_rag_resources())
            self.assertEqual([c.args[0] for c in load.call_args_list], ["cuda", "cpu"])
            self.assertEqual((server.rag_device, server.rag_embed_model, server.rag_reranker), ("cpu", 1, 2))

    def test_prefetch_only_paired_stems_and_preserve_fifo(self):
        turns = queue.Queue()
        done = threading.Event()
        done.set()
        second_started = threading.Event()
        def transcribe(task):
            if task.order_index == 1:
                second_started.set()
            return task.speaker_id

        for paired in (False, True):
            second_started.clear()
            for i in range(3):
                task = server.SpeakerTurnTask(np.ones(16000), 0, 1, "segment", i, 3, str(i),
                                              speaker_id=str(i), shared_reply=i < 2 and paired)
                turns.put(task)
            with patch.object(server, "_transcribe_turn", side_effect=transcribe):
                stream = server._recognized_turns(turns, done)
                self.assertEqual(next(stream)[1], "0")
                self.assertEqual(second_started.wait(.5 if paired else 0), paired)
                self.assertEqual([text for _, text in stream], ["1", "2"])

    def test_prefetch_failure_keeps_later_turn(self):
        turns = queue.Queue()
        done = threading.Event()
        done.set()
        for i in range(3):
            turns.put(server.SpeakerTurnTask(np.ones(8000), 0, 1, "s", i, 3, str(i), shared_reply=True))
        with patch.object(server, "_transcribe_turn", side_effect=["one", RuntimeError("decode"), "three"]):
            self.assertEqual([text for _, text in server._recognized_turns(turns, done)], ["one", None, "three"])

    def test_only_digital_silence_skips_asr(self):
        with patch.object(server, "_transcribe", return_value="quiet") as decode:
            self.assertIsNone(server.recognize_audio(np.zeros(900)))
            self.assertEqual(server.recognize_audio(np.full(900, 1e-5)), "quiet")
            decode.assert_called_once()

    def test_standalone_role_label_does_not_delay_spoken_answer(self):
        from unittest.mock import MagicMock
        tokenizer = MagicMock()
        tokenizer.return_value.to.return_value = {}
        memory = dict(recent_messages=[], speaker_map={}, speaker_facts={}, facts=[])
        pieces = ["spk_", "002:", " 请继续。"]
        with (
            patch.object(server, "tokenizer", tokenizer),
            patch.object(server, "model", MagicMock()),
            patch.object(server, "TextIteratorStreamer", return_value=iter(pieces)),
            patch.object(server, "retrieve_rag_context", return_value=""),
            patch.object(server, "send_text_to_tts_service") as send,
        ):
            text = server._reply("你好", "room:1", object(), "spk_002", "B", .8, memory, None)
        self.assertEqual(text, "spk_002: 请继续。")
        self.assertEqual([call.args[0] for call in send.call_args_list], ["请继续。"])

    def test_shared_reply_preserves_complete_sentences_and_history(self):
        from unittest.mock import MagicMock
        tokenizer = MagicMock()
        tokenizer.return_value.to.return_value = {}
        memory = dict(recent_messages=[], speaker_map={}, speaker_facts={}, facts=[])
        pieces = ["spk_", "002:", " 还剩", "3.5小时，", "足够了。", "还要再查吗？"]
        with patch.object(server, "tokenizer", tokenizer), patch.object(server, "model", MagicMock()), \
                patch.object(server, "TextIteratorStreamer", return_value=iter(pieces)), \
                patch.object(server, "retrieve_rag_context", return_value=""), \
                patch.object(server, "send_text_to_tts_service") as send:
            text = server._reply("还有多久", "room:1", object(), "spk_002", "B", .8,
                                 memory, None, shared_reply=True)
        self.assertEqual([c.args[0] for c in send.call_args_list], ["还剩3.5小时，", "足够了。", "还要再查吗？"])
        self.assertEqual(text, "还剩3.5小时，足够了。还要再查吗？")
        self.assertEqual(memory["recent_messages"][-1]["content"], text)

    def test_short_consensus_requires_session_and_all_views(self):
        bank = {"A": ("first",), "B": ("second",)}
        scores = {"A": (.18, .24, .23), "B": (.16, .14, .15)}
        check = server.SpeakerTracker._short_consensus
        self.assertEqual(check(bank, scores, {"A": .27, "B": .16})[0], "A")
        for recent in ({"A": .3}, {"A": .25, "B": .24}, {"A": .21, "B": .31}):
            self.assertIsNone(check(bank, scores, recent))
        for competitor in ((.175, .1, .1), (.1, .21, .1), (.1, .1, .22), (.1, .1, np.nan)):
            self.assertIsNone(check(bank, dict(scores, B=competitor), {"A": .27, "B": .16}))

    def test_short_recovery_needs_one_distinct_verified_partner(self):
        from unittest.mock import Mock
        tracker = Mock()
        known, other, missing = ("A", "A", .5), ("B", "B", .2), ("unknown", "", 0.)
        for prior, recovered, expected in [([missing, missing], other, False),
                                           ([known, missing], known, False),
                                           ([known, missing], other, True)]:
            turns = [{"audio": np.ones(14000)} for _ in range(2)]
            tracker.separated_identity.side_effect = prior
            tracker.short_pair_identity.return_value = recovered
            self.assertEqual(server.verified_pair(tracker, turns), expected)
            if expected:
                self.assertEqual([t["verified_identity"] for t in turns], [known, other])
            else:
                self.assertTrue(all("verified_identity" not in t for t in turns))

    def test_short_template_roundtrip_and_legacy_profile(self):
        from unittest.mock import Mock
        embedder = Mock()
        embedder.encode.return_value = np.array([1., 0.], dtype=np.float32)
        clips = [np.ones(32000, dtype=np.float32)] * 2
        with tempfile.TemporaryDirectory() as folder, patch("speaker_registry.session_voice_embedding", return_value=None):
            path = str(Path(folder) / "roles.json")
            registry = server.SpeakerRegistry(path)
            registry.register_audio("A", clips, embedder, "A")
            registry.register_embeddings("B", [embedder.encode.return_value], "B")
            rows = {r["speaker_id"]: r for r in server.SpeakerRegistry(path).get_speakers()}
            np.testing.assert_allclose(rows["A"]["short_reference"], [1., 0.])
            self.assertNotIn("short_reference", rows["B"])

    def test_verified_asr_retry_only_removes_zero_padding(self):
        signal = np.linspace(.1, .5, 8000, dtype=np.float32)
        padded = np.pad(signal, (800, 200))
        with patch.object(server, "_transcribe", side_effect=[None, None, "hello"]) as decode:
            self.assertIsNone(server.recognize_audio(padded))
            self.assertEqual(server.recognize_audio(padded, verified_short=True), "hello")
            np.testing.assert_array_equal(decode.call_args.args[1], signal)

    def test_dual_confirmed_solo_provides_next_turn_reference(self):
        t=server.SpeakerTracker(); vec=np.array([1.,0.],dtype=np.float32)
        with patch.object(t,"_level_embeddings",return_value=(vec,vec)), patch.object(
                t,"_decide_embedding",return_value=("unknown","",0.)), patch.object(
                t,"enrolled_crosscheck",return_value=("A","A",.39)), patch.object(
                server,"session_voice_embedding",return_value=vec):
            self.assertEqual(t.identify_turn(np.ones(16000,dtype=np.float32),0,1)[0],"A")
        np.testing.assert_array_equal(t.session_voice_examples["A"][0],vec)
    def test_backup_pair_is_used_whole_or_original_mix_is_kept(self):
        import base64
        from unittest.mock import Mock
        wav=np.zeros(16000,dtype=np.float32)
        enc=lambda k:base64.b64encode(np.full_like(wav,k).tobytes()).decode()
        response=dict(turns=[dict(start=0,end=1,audio_base64=enc(i),verify_probe=True,
                                  separation_applied=True,overlap=True,separation_model="first") for i in (1,2)],
                      backup_pair=dict(model="backup",audio=[enc(3),enc(4)]))
        class Socket:
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def send(self,*args):pass
            async def recv(self):return json.dumps(response)
        for last,expected in [("B",["backup","backup"]),("A",[None]),("unknown",[None])]:
            tracker=Mock()
            tracker.short_pair_identity.return_value=None
            tracker.separated_identity.side_effect=lambda x:({1:"A",2:"unknown",3:"A",4:last}[int(x[0])],"",0.)
            with patch("websockets.connect",return_value=Socket()), patch.dict(os.environ,COMBOT_PAIR_RETRY="1"):
                result=server.diarize_audio_segments(wav,16000,tracker=tracker)
            self.assertEqual([x.get("separation_model") for x in result],expected)
            self.assertEqual([int(x["audio"][0]) for x in result],[3,4] if last=="B" else [0])

    def test_enrolled_crosscheck_rejects_absent_or_competing_secondary_template(self):
        from types import SimpleNamespace
        t=server.SpeakerTracker(); x,y=np.eye(2,dtype=np.float32)
        w=np.eye(256,dtype=np.float32)
        t.profiles=[SimpleNamespace(speaker_id=n,role_name=n,centroid=v,wespeaker_embedding=None)
                    for n,v in (("A",x),("B",y))]
        audio=np.ones(16000,dtype=np.float32)
        with patch.dict(os.environ,COMBOT_DUAL_ENROLL="1"):
            self.assertIsNone(t.enrolled_crosscheck(audio,x,x))
            for i,profile in enumerate(t.profiles):profile.wespeaker_embedding=w[i].tolist()
            with patch.object(server,"session_voice_embedding",return_value=w[1]):
                self.assertIsNone(t.enrolled_crosscheck(audio,x,x))
            with patch.object(server,"session_voice_embedding",return_value=w[0]):
                self.assertEqual(t.enrolled_crosscheck(audio,x,x)[0],"A")
        self.assertIsNone(t.last_active_speaker_id)

    def test_nested_overlap_is_processed_once(self):
        tracks = [dict(start=0, end=4, speaker="A"), dict(start=1, end=3, speaker="B"),
                  dict(start=2, end=3, speaker="C")]
        spans = diar.partition_turns(tracks)
        self.assertEqual([s["labels"] for s in spans], [("A",), ("A","B"), ("A","B","C"), ("A",)])
        rate = 16000
        with patch.dict(os.environ, COMBOT_TRACK_SEP="1"), patch.object(diar, "diarize", return_value=spans), patch.object(
                diar, "separate_overlap", side_effect=lambda x,n,d,scene: [x.copy() for _ in range(n)]) as sep:
            os.environ.pop("COMBOT_SCENE", None)
            result = diar.process_request(np.ones(rate * 4), rate, "overlap", "cpu")
        self.assertEqual([c.args[1] for c in sep.call_args_list], [2,2,3])
        self.assertEqual(len(result["turns"]), 7)

    def test_short_overlap_is_centered_and_cropped_for_both_scenes(self):
        import base64
        rate = 16000
        for scene, expected in [("外呼", "MossFormer2_SS_16K"), ("试驾", "sepformer-wsj02mix")]:
            for size, start, end in [(5000, 0, 320), (20000, 19400, 20000), (20000, 8000, 10400)]:
                wave = np.linspace(0.01, 0.8, size, dtype=np.float32)
                span = dict(start=start/rate, end=end/rate, labels=["A", "B"], speaker="A+B", overlap=True)
                with patch.object(diar, "diarize", return_value=[span]), patch.object(
                        diar, "separate_overlap", side_effect=lambda x,n,d,sc: [x, -x]) as split:
                    turns = diar.process_request(wave, rate, "short", "cpu", scene)["turns"]
                self.assertEqual(len(split.call_args.args[0]), 12800)
                self.assertEqual([t["separation_model"] for t in turns], [expected,expected])
                for sign, turn in zip((1,-1), turns):
                    samples = np.frombuffer(base64.b64decode(turn["audio_base64"]), dtype=np.float32)
                    np.testing.assert_array_equal(samples, sign*wave[start:end])

    def test_merge_local_speech_preserves_identity_and_overlap_boundaries(self):
        audio = np.arange(16000, dtype=np.float32)
        def span(s, e, name, overlap=False):
            return dict(start=s, end=e, speaker=name, overlap=overlap, audio=audio[int(s*16000):int(e*16000)])
        turns = [span(0,.1,"a"), span(.14,.25,"a"), span(.26,.35,"b"),
                 span(.35,.45,"b",True), span(.45,.55,"b")]
        merged = server.merge_local_fragments(turns, audio, 16000)
        self.assertEqual(len(merged), 4)
        np.testing.assert_array_equal(merged[0]["audio"], audio[:4000])
        self.assertEqual(turns[0]["end"], .1)

    def test_duplicate_stems_cannot_trigger_a_retry_split(self):
        a = np.sin(np.arange(16000, dtype=np.float32)*.06)
        self.assertFalse(diar.credible_second_stream([a, a*.7]))
        self.assertFalse(diar.credible_second_stream([a]))

    def test_confirmed_weak_track_survives_level_change(self):
        rng = np.random.default_rng(11)
        a, b = rng.normal(size=(2, 8192)).astype(np.float32)
        with patch("faster_whisper.vad.get_vad_model", return_value=lambda x: np.full(len(x)//512, .98)):
            for gain in (1., .03, .004):
                self.assertTrue(diar.credible_second_stream([a, b*gain]))
                self.assertFalse(diar.credible_second_stream([a, a*gain]))

    def test_relaxed_short_track_requires_a_matching_recent_example(self):
        from types import SimpleNamespace
        tracker = server.SpeakerTracker()
        enroll, other, residual = np.eye(3, dtype=np.float32)
        tracker.profiles = [SimpleNamespace(speaker_id=name, role_name=name, centroid=vec)
                            for name, vec in (("A", enroll), ("B", other))]
        view = server.normalize_vector(.36*enroll+.93*residual)
        audio = np.sin(np.arange(13000, dtype=np.float32)*.12)
        with patch.object(server, "compute_speaker_embedding", return_value=view):
            self.assertEqual(tracker.separated_identity(audio)[0], "unknown")
            tracker.recent_voice_examples["A"] = [view]
            self.assertEqual(tracker.separated_identity(audio)[0], "A")
            tracker.recent_voice_examples["B"] = [view]
            self.assertEqual(tracker.separated_identity(audio)[0], "unknown")

    def test_separated_voice_has_no_enrollment_side_effect(self):
        tracker = server.SpeakerTracker()
        audio = np.ones(16000, dtype=np.float32)
        vector = np.array([1.,0.], dtype=np.float32)
        with patch.object(server,"compute_speaker_embedding",return_value=vector):
            for _ in range(2):
                self.assertEqual(tracker.separated_identity(audio)[0],"unknown")
        self.assertFalse(tracker.profiles)
        self.assertIsNone(tracker.last_active_speaker_id)

    def test_second_encoder_must_agree_with_enrollment_on_a_short_track(self):
        from types import SimpleNamespace
        tracker = server.SpeakerTracker()
        a,b,z = np.eye(3,dtype=np.float32)
        tracker.profiles = [SimpleNamespace(speaker_id=n,role_name=n,centroid=v)
                            for n,v in (("A",a),("B",b))]
        tracker.session_voice_examples = {"A":[a],"B":[b]}
        weak = server.normalize_vector(.2*a+.98*z)
        wave = np.ones(12000,dtype=np.float32)
        with patch.object(tracker,"_level_embeddings",return_value=(weak,weak)):
            with patch.object(server,"session_voice_embedding",return_value=b):
                self.assertEqual(tracker.separated_identity(wave)[0],"unknown")
            with patch.object(server,"session_voice_embedding",return_value=a):
                self.assertEqual(tracker.separated_identity(wave)[0],"A")

    def test_identity_confirmation_and_reload(self):
        a, b = np.eye(2, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder, patch.object(server, "compute_speaker_embedding", side_effect=lambda x,s: x):
            path = str(Path(folder) / "profiles.json")
            tracker = server.SpeakerTracker(profile_store_path=path)
            def label(x):
                return tracker.identify_speaker(x, 0, 1)[0]
            self.assertEqual(label(a), "unknown")
            first = label(a)
            self.assertNotEqual(first, "unknown")
            self.assertEqual(label(b), "unknown")
            second = label(b)
            self.assertNotIn(second, (first, "unknown"))
            self.assertEqual(label(a), "unknown")
            self.assertEqual(label(a), first)
            tracker = server.SpeakerTracker(profile_store_path=path)
            self.assertEqual(label(b), second)

    def test_single_profile_requires_strong_open_set_match(self):
        primary = np.array([1, 0], dtype=np.float32)
        other = np.array([.63, (1-.63**2)**.5], dtype=np.float32)
        tracker = server.SpeakerTracker(high_confidence_threshold=.78, medium_confidence_threshold=.60)
        with patch.object(server, "compute_speaker_embedding", side_effect=lambda x,s: x):
            tracker.identify_speaker(primary, 0, 1)
            a = tracker.identify_speaker(primary, 0, 1)[0]
            self.assertEqual(tracker.identify_speaker(other, 0, 1)[0], "unknown")
            b = tracker.identify_speaker(other, 0, 1)[0]
            self.assertNotIn(b, (a, "unknown"))
            tie = (primary + other) / np.linalg.norm(primary + other)
            self.assertEqual(tracker.identify_speaker(tie, 0, 1)[0], "unknown")

    def test_novel_long_turn_counts_as_one_enrollment_observation(self):
        audio = np.zeros(32000, np.float32)
        vector = np.array([1., 0.], np.float32)
        with patch.dict("os.environ", COMBOT_FIX_ID="1"), patch.object(server, "compute_speaker_embedding", return_value=vector):
            tracker = server.SpeakerTracker()
            self.assertEqual(tracker.identify_turn(audio, 0., 2.)[0], "unknown")
            self.assertFalse(tracker.profiles)
            self.assertNotEqual(tracker.identify_turn(audio, 4., 6.)[0], "unknown")
            self.assertEqual(len(tracker.profiles), 1)

    def test_endpoint_keeps_weak_pauses_and_shortens_deep_quiet(self):
        from meeting_endpoint import MeetingEndpoint
        speech = np.full(4800, .015, dtype=np.float32)
        silence = np.zeros(3840, dtype=np.float32)
        detector = MeetingEndpoint(16000, .65)
        self.assertFalse(list(detector.feed(speech)))
        self.assertFalse(list(detector.feed(silence[:-160])))
        (start, audio), = detector.feed(silence[-160:])
        self.assertEqual(start, 0)
        np.testing.assert_array_equal(audio, np.r_[speech, silence[:1280]])
        detector = MeetingEndpoint(16000, .65)
        pause = np.full(5600, .00025, dtype=np.float32)
        joined = np.r_[speech, pause, speech]
        self.assertFalse(list(detector.feed(joined)))
        (_, audio), = detector.feed(silence)
        np.testing.assert_array_equal(audio[:len(joined)], joined)

    def test_playback_backpressure_preserves_pcm_and_wakes_on_stop(self):
        from AudioClient import AudioClient, CircularQueue
        client = AudioClient(CircularQueue())
        client.playback_queue = queue.Queue(maxsize=1)
        client.running = True
        audio = np.arange(2 * client.playback_block + 17, dtype=np.float32)
        worker = threading.Thread(target=client._queue_playback, args=(audio,), daemon=True)
        worker.start()
        blocks = [client.playback_queue.get(timeout=2) for _ in range(3)]
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertTrue(all(len(b) <= 640 for b in blocks))
        np.testing.assert_array_equal(np.concatenate(blocks), audio)
        client.playback_queue.put(audio)
        worker = threading.Thread(target=client._queue_playback, args=(audio,), daemon=True)
        worker.start()
        client.running = False
        worker.join(1)
        self.assertFalse(worker.is_alive())

    def test_first_hop_does_not_modify_other_model_families(self):
        from types import SimpleNamespace
        from tts_service import configure_stream
        engine = SimpleNamespace(flow=SimpleNamespace(input_frame_rate=50),
                                 token_min_hop_len=100, token_overlap_len=20)
        configure_stream(SimpleNamespace(model=engine))
        self.assertEqual(engine.token_min_hop_len, 70)
        self.assertEqual(engine.token_overlap_len, 20)
        other = SimpleNamespace(token_hop_len=25)
        configure_stream(SimpleNamespace(model=other))
        self.assertEqual(vars(other), {"token_hop_len": 25})

    def test_quiet_endpoint_keeps_sample_positions_across_packet_sizes(self):
        from meeting_endpoint import MeetingEndpoint
        audio = np.r_[np.zeros(3200), np.full(4800, .003), np.zeros(16000)].astype(np.float32)
        def outputs(block):
            detector = MeetingEndpoint(16000, .45)
            hits = [hit for pos in range(0, len(audio), block) for hit in detector.feed(audio[pos:pos+block])]
            return hits + list(detector.flush())
        a, b = outputs(800), outputs(267)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)
        self.assertEqual(a[0][0], b[0][0])
        self.assertLess(a[0][0], 3200)
        np.testing.assert_array_equal(a[0][1], b[0][1])
        np.testing.assert_array_equal(a[0][1], audio[a[0][0]:a[0][0]+len(a[0][1])])

    def test_private_memory_and_unknown_turns(self):
        def reply(text, client, conn, sid, role, confidence, memory, path):
            before = [m["content"] for m in memory["recent_messages"]]
            mem.append_message(memory, "user", text)
            if path:
                mem.save_memory(memory, path)
            return before
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, COMBOT_DATA_DIR=folder), patch.object(server, "_reply", side_effect=reply):
            def say(host, sid, text):
                return server.process_conversation_streaming(text, host, speaker_id=sid)
            self.assertEqual(say("room:1", "A", "secret"), [])
            self.assertEqual(say("room:1", "B", "another"), [])
            self.assertEqual(say("room:9", "A", "back"), ["secret"])
            self.assertEqual(say("elsewhere:1", "A", "new"), [])
            self.assertEqual(say("room:1", "unknown", "guest"), [])
            self.assertEqual(say("room:1", "unknown", "guest2"), [])
            self.assertEqual(say("room:1", "C", "now confirmed"), [])

    def test_bounded_queue_and_chunking(self):
        q = queue.Queue(2)
        for n in range(3):
            server.put_queue_drop_oldest(q, n, "test")
        self.assertEqual([q.get(), q.get()], [1, 2])
        self.assertEqual(chunk_text("0123456789", 6, 2), ["012345", "456789"])

    def test_asr_retries_current_turn_on_cuda_failure(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        gpu, cpu = Mock(), Mock()
        gpu.transcribe.side_effect = RuntimeError("cuBLAS failed")
        cpu.transcribe.return_value = ([SimpleNamespace(text="你好")], None)
        with patch.object(server, "voice_model", gpu), patch.object(server, "voice_device", "cuda"), patch.object(server, "WhisperModel", return_value=cpu) as load:
            for _ in range(2):
                self.assertEqual(server.recognize_audio(np.full(1600, .01, dtype=np.float32)), "你好")
            load.assert_called_once()
            self.assertEqual(cpu.transcribe.call_count, 2)

    def test_python_client_accepts_quiet_pcm(self):
        from AudioClient import AudioClient, CircularQueue
        client = AudioClient(CircularQueue())
        a, b = socket.socketpair()
        client.running = True
        client.sock = a
        client.receiver_thread_event = threading.Event()
        thread = threading.Thread(target=client._receive_loop)
        thread.start()
        try:
            with b:
                payload = bytes(320)
                b.sendall(struct.pack(">I", len(payload)) + payload)
                self.assertEqual(len(client.playback_queue.get(timeout=2)), 160)
        finally:
            client.running = False
            client._close()
            thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_socket_to_inference_drains_after_eof(self):
        writer, reader = socket.socketpair()
        turns = []
        with writer, tempfile.TemporaryDirectory() as folder, ExitStack() as ctx:
            for name, value in (("SAVE_DIR", folder), ("SPEAKER_PROFILE_DIR", folder),
                                ("SPEAKER_REGISTRY_PATH", str(Path(folder)/"roles.json")),
                                ("speaker_registry", None)):
                ctx.enter_context(patch.object(server, name, value))
            ctx.enter_context(patch.object(server, 'endpoint_contains_speech', return_value=True))
            ctx.enter_context(patch.object(server, "diarize_audio_segments", return_value=[]))
            ctx.enter_context(patch.object(server, "compute_speaker_embedding", return_value=None))
            ctx.enter_context(patch.object(server, "recognize_audio", return_value="你好"))
            ctx.enter_context(patch.object(server, "process_conversation_streaming", side_effect=lambda *args: turns.append(args)))
            thread = threading.Thread(target=server.handle_client, args=(reader, ("room", 2)), daemon=True)
            thread.start()
            audio = np.r_[np.full(3200, 4000), np.zeros(1600)].astype("<i2").tobytes()
            packet = struct.pack(">I", len(audio)) + audio
            writer.sendall(packet[:2])
            writer.sendall(packet[2:] + packet)
            writer.shutdown(socket.SHUT_WR)
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual([t[0] for t in turns], ["你好", "你好"])
            self.assertTrue(all(t[3] == "unknown" for t in turns))

    def test_tts_order_framing_and_resampling(self):
        requests = []
        def handle(ws):
            for msg in ws:
                req = json.loads(msg)
                requests.append(req["text"])
                ws.send(json.dumps(dict(status="success", request_id=req["request_id"], sample_rate=32000)))
                ws.send(np.full(320, len(requests), dtype="<i2").tobytes())
                ws.send(json.dumps(dict(status="end", request_id=req["request_id"])))
        with serve(handle, "127.0.0.1", 0) as ws_server:
            threading.Thread(target=ws_server.serve_forever, daemon=True).start()
            a, b = socket.socketpair()
            with a, b:
                b.settimeout(4)
                out = SpeechOutput(a, f"ws://127.0.0.1:{ws_server.socket.getsockname()[1]}", 16000)
                try:
                    for word in ("你好", "再见"):
                        out.submit(word)
                    for value in (1, 2):
                        size, = struct.unpack(">I", server.recv_exact(b, 4))
                        pcm = np.frombuffer(server.recv_exact(b, size), dtype="<i2")
                        self.assertEqual(len(pcm), 160)
                        self.assertTrue(np.all(pcm == value))
                finally:
                    out.close()
            ws_server.shutdown()
        self.assertEqual(requests, ["你好","再见"])


if __name__ == "__main__":
    unittest.main()
