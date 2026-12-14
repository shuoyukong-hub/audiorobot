import os

# 禁用网络下载，强制使用本地模型
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import socket
import struct
import numpy as np
import threading
import time
import queue
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Optional, List, Tuple, Dict
import sys
import tempfile
import subprocess
import io
import json
import asyncio
import uuid
from dataclasses import dataclass

from memory_utils import atomic_json, speaker_memory_path, load_memory, save_memory, append_message
from speaker_registry import session_voice_embedding, SpeakerEmbedder, SpeakerRegistry, patch_torchaudio_for_speechbrain
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
import torch
from faster_whisper import WhisperModel
import re
import soundfile as sf
import websockets
from websockets.exceptions import ConnectionClosed, InvalidURI
from datetime import datetime

HOST = os.getenv("COMBOT_BIND_HOST", "127.0.0.1")
PORT = 9000
SAMPLE_RATE = 16000

# =====================
# 自動保存參數
# =====================
SAVE_DIR = os.getenv("COMBOT_RECORDINGS", "./recorded_audio")
AUTO_SAVE_INTERVAL = 10  # 每10秒保存一次
os.makedirs(SAVE_DIR, exist_ok=True)

# WebSocket TTS 服务器配置
TTS_WS_HOST = "127.0.0.1"
TTS_WS_PORT = 8765
TTS_WS_URL = f"ws://{TTS_WS_HOST}:{TTS_WS_PORT}"

# 模型路径配置
MODEL_PATH = os.getenv("QWEN_MODEL_PATH", "./mod/Qwen3-4B")
VOICE_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "./mod/faster-whisper-small")
RAG_VECTOR_DB_DIR = os.getenv("COMBOT_VECTOR_DB", "./vector_db")
RAG_TOP_K = 5
RAG_TOP_N = 3

import dialogue_rag
import personal_memory
import fact_fields
import mandarin_pipeline
import speech_reconcile
import voice_windows
from stream_guard import LiveGuard

MEMORY_V2 = os.getenv("COMBOT_MEMORY_V2") == "1"
mandarin_decoder = None
generation_lock = threading.RLock()
voice_context = threading.local()
MEMORY_MODE = os.environ.get("COMBOT_MEMORY_MODE", "summary")
if MEMORY_MODE not in ("summary", "fixed", "personal_rag"):
    raise ValueError("COMBOT_MEMORY_MODE must be fixed, summary or personal_rag")


def memory_mode(client_host):
    return MEMORY_MODE


def memory_event(kind, **fields):
    """Optional in-process telemetry hook. Never record private text by default."""
    pass


# 系统设定
SYSTEM_PROMPT = (
    "你是一个友好的对话伙伴。用简洁、自然的语言，就像日常聊天一样。不要输出任何表情,不要分点，用一整段话来对话。"
    "这是一个多角色对话场景，你会看到不同说话人的角色标记。请严格区分不同角色，不要把一个角色的身份、偏好和上下文混淆到另一个角色身上。"
    "如果当前说话人身份不确定，请使用中性方式回复，不要擅自认定身份。"
)

# 对话管理参数
SUMMARY_TRIGGER_ROUNDS = 10  # 当用户轮数超过此值时触发摘要生成
FACT_EXTRACTION_INTERVAL = 20  # 每多少轮提取一次事实（低频调用）

# 退出命令集合（优化查找速度）
EXIT_COMMANDS = {'退出', '结束', 'quit', 'exit', 'bye', '再见'}

# 全局变量：模型和记忆（每个客户端使用独立的记忆）
models_loaded = False
tokenizer = None
model = None
voice_model = None
voice_device = None
voice_fallback_lock = threading.Lock()

rag_lock = threading.RLock()
rag_device = None
rag_initialized = False
rag_enabled = False
rag_chunks_with_source = None
rag_embeddings = None
rag_embed_model = None
rag_reranker = None
DATA_DIR = os.getenv("COMBOT_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
SPEAKER_PROFILE_DIR = os.path.join(DATA_DIR, "speaker_profiles")
SPEAKER_REGISTRY_PATH = os.path.join(DATA_DIR, "speaker_registry.json")
SPEAKER_MODEL_CACHE_DIR = os.path.join(DATA_DIR, "speechbrain_cache")
speaker_embedder = None
speaker_registry = None
speaker_components_lock = threading.Lock()
speaker_embedder_warning_logged = False
diarization_warning_logged = False

DIARIZE_WS_HOST = "127.0.0.1"
DIARIZE_WS_PORT = 8767
DIARIZE_WS_URL = f"ws://{DIARIZE_WS_HOST}:{DIARIZE_WS_PORT}"


@dataclass
class RawMixedSegmentTask:
    """静音粗切得到的一整段混合音频任务。"""
    audio: np.ndarray
    start_ts: float
    end_ts: float
    segment_id: str
    preview: object = None


@dataclass
class SpeakerTurnTask:
    """从混合段中拆出的单说话人片段任务。"""
    audio: np.ndarray
    start_ts: float
    end_ts: float
    segment_id: str
    order_index: int
    total_turns: int
    local_label: str
    speaker_id: str = "unknown"
    role_name: str = "未知用户"
    confidence: float = 0.0
    overlap: bool = False
    separation_applied: bool = False
    verified_identity: Optional[Tuple[str, str, float]] = None
    shared_reply: bool = False
    preview: object = None
    refined_voice: bool = False


@dataclass
class SpeakerProfile:
    """在线维护的说话人原型。"""
    speaker_id: str
    role_name: str
    centroid: np.ndarray
    created_at: float
    last_seen_ts: float
    hit_count: int = 1
    wespeaker_embedding: Optional[list] = None
    short_reference: Optional[list] = None


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """对向量做 L2 归一化。"""
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector.astype(np.float32, copy=False)
    return (vector / norm).astype(np.float32, copy=False)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """计算余弦相似度。"""
    if vec_a is None or vec_b is None:
        return 0.0
    if vec_a.size == 0 or vec_b.size == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b))


def _resolve_speaker_model_path() -> str:
    """优先使用本地 SpeechBrain ECAPA 模型目录。"""
    local_path = os.environ.get(
        "SPEAKER_MODEL_PATH",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod", "spkrec-ecapa-voxceleb"),
    )
    if os.path.isdir(local_path):
        return local_path
    return "speechbrain/spkrec-ecapa-voxceleb"




def _get_speaker_registry() -> SpeakerRegistry:
    global speaker_registry
    with speaker_components_lock:
        if speaker_registry is None:
            speaker_registry = SpeakerRegistry(SPEAKER_REGISTRY_PATH,
                high_confidence_threshold=float(os.getenv("COMBOT_SPEAKER_HIGH", "0.78")),
                medium_confidence_threshold=float(os.getenv("COMBOT_SPEAKER_MEDIUM", "0.68")))
        return speaker_registry


def _get_speaker_embedder() -> SpeakerEmbedder:
    global speaker_embedder
    with speaker_components_lock:
        if speaker_embedder is None:
            speaker_embedder = SpeakerEmbedder(
                model_source=_resolve_speaker_model_path(),
                cache_dir=SPEAKER_MODEL_CACHE_DIR,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        return speaker_embedder




def compute_speaker_embedding(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """
    优先使用成熟的 SpeechBrain ECAPA-TDNN 声纹模型。
    无可用声纹时返回 None，让本轮使用临时上下文。
    """
    global speaker_embedder_warning_logged
    try:
        embedder = _get_speaker_embedder()
        embedding = embedder.encode(audio, sample_rate)
        if embedding is not None:
            return embedding
    except Exception as e:
        if not speaker_embedder_warning_logged:
            print(f"⚠️ ECAPA 声纹模型不可用，本轮按未知说话人处理: {e}")
            speaker_embedder_warning_logged = True
    return None


profile_locks = [threading.Lock() for _ in range(64)]
memory_locks = [threading.Lock() for _ in range(64)]

class SpeakerTracker:
    """注册模板优先的在线说话角色跟踪器。"""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        match_threshold: float = 0.82,
        update_alpha: float = 0.18,
        switch_confirm_windows: int = 2,
        profile_store_path: str = None,
        registry: SpeakerRegistry = None,
        high_confidence_threshold: float = 0.78,
        medium_confidence_threshold: float = 0.68,
    ):
        self.sample_rate = sample_rate
        self.match_threshold = match_threshold
        self.update_alpha = update_alpha
        self.switch_confirm_windows = max(1, switch_confirm_windows)
        self.lock = profile_locks[hash(profile_store_path) % len(profile_locks)]
        self.profiles: List[SpeakerProfile] = []
        self.next_speaker_index = 0
        self.last_active_speaker_id = None
        self.last_active_role_name = "未知用户"
        self.last_active_time = 0.0
        self.pending_speaker_id = None
        self.pending_role_name = None
        self.pending_count = 0
        self.pending_confidence = 0.0
        self.profile_store_path = profile_store_path
        self._save_counter = 0
        self.registry = registry
        self.recent_voice_examples = {}
        self.session_voice_examples = {}
        self.high_confidence_threshold = high_confidence_threshold
        self.medium_confidence_threshold = medium_confidence_threshold
        self._load_profiles()

    @staticmethod
    def _to_chinese_number(index: int) -> str:
        digits = "零一二三四五六七八九"
        if index <= 10:
            return "十" if index == 10 else digits[index]
        if index < 20:
            return "十" + digits[index % 10]
        if index < 100:
            tens = index // 10
            ones = index % 10
            if ones == 0:
                return digits[tens] + "十"
            return digits[tens] + "十" + digits[ones]
        return str(index)

    def _next_role_name(self) -> str:
        index = self.next_speaker_index
        self.next_speaker_index += 1
        return f"角色{self._to_chinese_number(index + 1)}"

    def _create_profile(self, embedding: np.ndarray, now_ts: float) -> SpeakerProfile:
        speaker_id = f"spk_{len(self.profiles) + 1:03d}"
        profile = SpeakerProfile(
            speaker_id=speaker_id,
            role_name=self._next_role_name(),
            centroid=normalize_vector(embedding),
            created_at=now_ts,
            last_seen_ts=now_ts,
            hit_count=1,
        )
        self.profiles.append(profile)
        self._save_profiles(force=True)
        return profile

    def _load_profiles(self):
        if not self.profile_store_path:
            return
        try:
            if not os.path.isfile(self.profile_store_path):
                return
            with open(self.profile_store_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            raw_profiles = payload.get("profiles", [])
            loaded_profiles: List[SpeakerProfile] = []
            max_index = 0
            for item in raw_profiles:
                centroid = np.asarray(item.get("centroid", []), dtype=np.float32)
                centroid = normalize_vector(centroid)
                if centroid.size == 0:
                    continue
                speaker_id = str(item.get("speaker_id", ""))
                role_name = str(item.get("role_name", "未知用户"))
                if not speaker_id:
                    continue
                loaded_profiles.append(
                    SpeakerProfile(
                        speaker_id=speaker_id,
                        role_name=role_name,
                        centroid=centroid,
                        created_at=float(item.get("created_at", time.time())),
                        last_seen_ts=float(item.get("last_seen_ts", time.time())),
                        hit_count=int(item.get("hit_count", 1)),
                        wespeaker_embedding=item.get("wespeaker_embedding"),
                        short_reference=item.get("short_reference"),
                    )
                )
                if speaker_id.startswith("spk_"):
                    try:
                        max_index = max(max_index, int(speaker_id.split("_")[1]))
                    except Exception:
                        pass
            self.profiles = loaded_profiles
            self.next_speaker_index = max(self.next_speaker_index, len(self.profiles), max_index)
        except Exception as e:
            print(f"⚠️ 加载说话人档案失败: {e}")

    def _save_profiles(self, force: bool = False):
        if not self.profile_store_path:
            return
        self._save_counter += 1
        if not force and self._save_counter % 5 != 0:
            return
        try:
            os.makedirs(os.path.dirname(self.profile_store_path), exist_ok=True)
            payload = {
                "updated_at": time.time(),
                "profiles": [
                    {
                        "speaker_id": p.speaker_id,
                        "role_name": p.role_name,
                        "centroid": p.centroid.tolist(),
                        "created_at": p.created_at,
                        "last_seen_ts": p.last_seen_ts,
                        "hit_count": p.hit_count,
                        **({"wespeaker_embedding": p.wespeaker_embedding} if p.wespeaker_embedding else {}),
                        **({"short_reference": p.short_reference} if p.short_reference else {}),
                    }
                    for p in self.profiles
                ],
            }
            atomic_json(self.profile_store_path, payload)
        except Exception as e:
            print(f"⚠️ 保存说话人档案失败: {e}")

    def _apply_switch_smoothing(self, raw_speaker_id: str, raw_role_name: str, raw_confidence: float, supported_turn=False) -> Tuple[str, str, float]:
        # 首次说话人或无活跃说话人，直接采用
        if supported_turn or (self.last_active_speaker_id is None and raw_confidence >= self.high_confidence_threshold):
            self.last_active_speaker_id = raw_speaker_id
            self.last_active_role_name = raw_role_name
            self.last_active_time = time.time()
            self.pending_speaker_id = None
            self.pending_role_name = None
            self.pending_count = 0
            self.pending_confidence = 0.0
            return raw_speaker_id, raw_role_name, raw_confidence

        # 与当前活跃说话人一致，重置待切换状态
        if raw_speaker_id == self.last_active_speaker_id:
            self.last_active_time = time.time()
            self.pending_speaker_id = None
            self.pending_role_name = None
            self.pending_count = 0
            self.pending_confidence = 0.0
            return raw_speaker_id, raw_role_name, raw_confidence

        # 候选切换累积计数
        if self.pending_speaker_id == raw_speaker_id:
            self.pending_count += 1
            self.pending_confidence = max(self.pending_confidence, raw_confidence)
        else:
            self.pending_speaker_id = raw_speaker_id
            self.pending_role_name = raw_role_name
            self.pending_count = 1
            self.pending_confidence = raw_confidence

        # 达到门槛才真正切换
        if self.pending_count >= self.switch_confirm_windows:
            self.last_active_speaker_id = self.pending_speaker_id
            self.last_active_role_name = self.pending_role_name
            self.last_active_time = time.time()
            switched_conf = self.pending_confidence
            switched_id = self.pending_speaker_id
            switched_role = self.pending_role_name
            self.pending_speaker_id = None
            self.pending_role_name = None
            self.pending_count = 0
            self.pending_confidence = 0.0
            return switched_id, switched_role, switched_conf

        # 待确认的轮次不使用任何已知说话人的记忆。
        return "unknown", "待确认", raw_confidence

    def separated_identity(self, audio):
        """Identify one separated stream without enrolling it or changing active-speaker state."""
        unknown = ("unknown", "待确认", 0.)
        if len(audio) < self.sample_rate * .45:
            return unknown
        full, level = self._level_embeddings(audio)
        if full is None or level is None:
            return unknown
        with self.lock:
            self._load_profiles()
            templates = {p.speaker_id: (p.role_name, p.centroid) for p in self.profiles}
            if self.registry:
                for item in self.registry.get_speakers():
                    vector = np.asarray(item.get("embedding", []), dtype=np.float32)
                    if item.get("speaker_id") and vector.shape == full.shape:
                        templates[item["speaker_id"]] = (item["role_name"], vector)
        def rank(view):
            return sorted(((cosine_similarity(view, vec), sid) for sid, (_, vec) in templates.items()
                           if vec.shape == view.shape), reverse=True)

        ranks = [rank(view) for view in (full, level)]
        if len(ranks[0]) < 2 or ranks[0][0][1] != ranks[1][0][1]:
            return unknown
        sid = ranks[0][0][1]
        score = min(row[0][0] for row in ranks)
        margin = min(row[0][0] - row[1][0] for row in ranks)
        if len(audio) >= self.sample_rate * .60 and score >= .43 and margin >= .16:
            return sid, templates[sid][0], score
        enrolled = self.enrolled_crosscheck(audio, full, level)
        if enrolled is not None:
            return enrolled
        if score >= .12 and margin >= .035 and self.session_voice_examples.get(sid):
            session_view = session_voice_embedding(audio)
            if session_view is not None:
                recent_scores = sorted(((max(cosine_similarity(session_view, e) for e in examples), speaker)
                                       for speaker, examples in self.session_voice_examples.items() if speaker in templates), reverse=True)
                best, winner = recent_scores[0]
                gap = best-recent_scores[1][0] if len(recent_scores)>1 else best
                required = .45 if len(recent_scores)==1 else .30
                if winner==sid and best>=required and gap>=.10:
                    return sid, templates[sid][0], min(score,best)
        if score < .25 or margin < .055 or not self.recent_voice_examples.get(sid):
            return unknown
        # Extract a second view from the active region. Reflection meets the
        # encoder's input length without counting padding as new speech.
        window = self.sample_rate // 50
        frames = audio[:len(audio)//window*window].reshape(-1, window)
        rms = np.sqrt(np.mean(frames*frames, axis=1))
        active = np.flatnonzero(rms > max(1e-6, .08*np.max(rms)))
        if len(active)*window < self.sample_rate*.32:
            return unknown
        voiced = audio[active[0]*window:(active[-1]+1)*window]
        pad = max(0, round(self.sample_rate*1.6)-len(voiced))
        view = compute_speaker_embedding(np.pad(voiced, (pad//2,pad-pad//2), mode="reflect"), self.sample_rate)
        if view is None:
            return unknown
        ranked = rank(view)
        if ranked[0][1] != sid or ranked[0][0] < .27 or ranked[0][0]-ranked[1][0] < .065:
            return unknown
        # A relaxed enrollment match needs independent support from earlier,
        # confidently attributed solo speech on this connection.
        recent = sorted(((max(cosine_similarity(view, e) for e in examples), speaker)
                         for speaker, examples in self.recent_voice_examples.items() if speaker in templates), reverse=True)
        if not recent or recent[0][1] != sid or recent[0][0] < .35:
            return unknown
        if len(recent) > 1 and recent[0][0]-recent[1][0] < .07:
            return unknown
        return sid, templates[sid][0], min(score, ranked[0][0], recent[0][0])

    def short_pair_identity(self, audio):
        """Recheck one ambiguous stem only after its partner passed the usual gates."""
        if self.sample_rate != 16000 or not 12800 <= len(audio) <= 19200:
            return None
        if len(self.recent_voice_examples) < 2 or not np.isfinite(audio).all():
            return None
        peak = float(np.max(np.abs(audio)))
        frames = audio[:len(audio)//320*320].reshape(-1, 320)
        if peak < 1e-4 or np.count_nonzero(np.mean(frames**2, axis=1) > (.03*peak)**2) < 16:
            return None
        with self.lock:
            bank = {p.speaker_id: (p.role_name, p.centroid, p.short_reference) for p in self.profiles}
            if self.registry:
                for item in self.registry.get_speakers():
                    bank[item["speaker_id"]] = (item["role_name"], np.asarray(item["embedding"], dtype=np.float32),
                                                item.get("short_reference"))
        if len(bank) < 2 or any(ref is None for _, _, ref in bank.values()):
            return None
        normalized = audio / peak * .8
        original = compute_speaker_embedding(normalized, self.sample_rate)
        # Repetition stabilizes pooling, but supplies no additional speech.
        repeated = compute_speaker_embedding(np.tile(normalized, 2), self.sample_rate)
        if original is None or repeated is None:
            return None
        scores = {}
        for sid, (_, centroid, ref) in bank.items():
            try:
                reference = np.asarray(ref, dtype=np.float32)
            except (TypeError, ValueError):
                return None
            if (reference.shape != repeated.shape or centroid.shape != repeated.shape
                    or not 0 < np.linalg.norm(reference) <= 1.00001):
                return None
            scores[sid] = (cosine_similarity(original, centroid), cosine_similarity(repeated, centroid),
                           float(repeated @ reference))
        recent = {sid: max(cosine_similarity(repeated, v) for v in examples)
                  for sid, examples in self.recent_voice_examples.items() if sid in bank and examples}
        return self._short_consensus(bank, scores, recent)

    @staticmethod
    def _short_consensus(bank, scores, recent):
        if len(recent) < 2 or len(scores) < 2:
            return None
        winner = None
        confidence = 1.
        # Full enrollment, repeated query, matched windows, then prior solo speech.
        for index, (minimum, gap) in enumerate(((.15, .01), (.20, .05), (.20, .06), (.20, .05))):
            values = recent if index == 3 else {sid: row[index] for sid, row in scores.items()}
            if not all(np.isfinite(v) for v in values.values()):
                return None
            ranked = sorted(((v, sid) for sid, v in values.items()), reverse=True)
            best, sid = ranked[0]
            if best < minimum or best - ranked[1][0] < gap or (winner is not None and winner != sid):
                return None
            winner = sid
            confidence = min(confidence, best)
        return winner, bank[winner][0], confidence

    def enrolled_crosscheck(self, audio, full, level, solo=False):
        """Require independent, competing enrollment matches without touching speaker state."""
        if os.getenv("COMBOT_DUAL_ENROLL", "1") != "1" or full is None or level is None or self.sample_rate!=16000:
            return None
        with self.lock:
            bank = {p.speaker_id:(p.role_name,p.centroid,getattr(p,"wespeaker_embedding",None)) for p in self.profiles}
            if self.registry:
                for entry in self.registry.get_speakers():
                    bank[entry["speaker_id"]]=(entry["role_name"],np.asarray(entry["embedding"],dtype=np.float32),entry.get("wespeaker_embedding"))
        independent = {}
        for sid, (_, _, value) in bank.items():
            vec = np.asarray(value,dtype=np.float32)
            if vec.shape==(256,) and np.isfinite(vec).all() and np.linalg.norm(vec)>1e-8:
                independent[sid] = vec
        if len(independent)<2:
            return None
        first = sorted(((cosine_similarity(full,e),sid) for sid,(_,e,_) in bank.items() if e.shape==full.shape),reverse=True)
        second = sorted(((cosine_similarity(level,e),sid) for sid,(_,e,_) in bank.items() if e.shape==level.shape),reverse=True)
        if len(first)<2 or first[0][1]!=second[0][1]:
            return None
        sid = first[0][1]
        if sid not in independent:
            return None
        vector = session_voice_embedding(audio)
        if vector is None:
            return None
        peers = sorted(((cosine_similarity(vector,e),name) for name,e in independent.items()),reverse=True)
        values = (min(first[0][0],second[0][0]), min(first[0][0]-first[1][0],second[0][0]-second[1][0]),
                  peers[0][0], peers[0][0]-peers[1][0])
        limits = (0.3, 0.15, 0.24, 0.2) if solo else (0.4, 0.1, 0.3, 0.13)
        if peers[0][1]!=sid or any(v<t for v,t in zip(values,limits)):
            return None
        return sid,bank[sid][0],min(values[0],values[2])

    def _level_embeddings(self, audio):
        required = int(self.sample_rate * .8)
        signal = np.pad(audio, (0, max(0, required-len(audio))))
        gain = min(32., .075/max(.0001, float(np.sqrt(np.mean(signal*signal)))),
                   .95/max(.0001, float(np.max(np.abs(signal)))))
        return (compute_speaker_embedding(signal, self.sample_rate),
                compute_speaker_embedding(signal * gain, self.sample_rate))

    def identify_turn(self, audio, start_ts, end_ts):
        if os.getenv("COMBOT_TRACK_ID", "1") == "1" and len(audio) >= self.sample_rate * .60:
            # Padding satisfies the encoder input length; it is never counted as speech.
            full, level_view = self._level_embeddings(audio)
            views = []
            if len(audio) >= self.sample_rate * 1.6:
                shift = len(audio)//4
                views = [compute_speaker_embedding(part, self.sample_rate)
                         for part in (audio[:-shift], audio[shift:])]
            decision = self._decide_embedding(full, start_ts, end_ts, views, level_view)
            enrolled = None
            if decision[0]=="unknown":
                enrolled = self.enrolled_crosscheck(audio,full,level_view,solo=True)
                if enrolled is not None:
                    with self.lock:
                        self.candidate = None
                        decision = self._apply_switch_smoothing(*enrolled,supported_turn=True)
            if MEMORY_V2 and decision[0]=="unknown" and getattr(voice_context,"whole_solo",False):
                try:
                    corroborated=voice_windows.short_confirm(self,audio,full,level_view,session_voice_embedding)
                except Exception as exc:
                    memory_event("cross_model_unavailable",reason=type(exc).__name__)
                    corroborated=None
                if corroborated:
                    with self.lock:
                        self.candidate=None
                        result=self._apply_switch_smoothing(*corroborated,supported_turn=True)
                    memory_event("cross_model_confirmation",sid=result[0],confidence=float(result[2]))
                    return result
            sid, _, confidence = decision
            if sid != "unknown" and (confidence >= .45 or enrolled is not None) and full is not None:
                examples = self.recent_voice_examples.setdefault(sid, [])
                examples.append(full.copy())
                del examples[:-3]
                session_view = session_voice_embedding(audio) if self.sample_rate==SAMPLE_RATE else None
                if session_view is not None:
                    examples = self.session_voice_examples.setdefault(sid, [])
                    examples.append(session_view)
                    del examples[:-3]
            return decision
        # The two cropped views are evidence for one decision, not separate
        # enrollment observations. Only distinct turns may create a new ID.
        if os.getenv("COMBOT_FIX_ID", "1") == "1" and len(audio) >= self.sample_rate * 1.6:
            shift = len(audio) // 4
            full = compute_speaker_embedding(audio, self.sample_rate)
            views = [compute_speaker_embedding(x, self.sample_rate)
                     for x in (audio[:-shift], audio[shift:])]
            return self._decide_embedding(full, start_ts, end_ts, views)
        # Alternate speakers can be confirmed within one sufficiently long turn.
        if len(audio) < int(self.sample_rate * 1.6):
            return self.identify_speaker(audio, start_ts, end_ts)
        # Overlapping windows retain enough phonetic context for short turns.
        shift = len(audio) // 4
        first = self.identify_speaker(audio[:-shift], start_ts, end_ts-shift/self.sample_rate)
        second = self.identify_speaker(audio[shift:], start_ts+shift/self.sample_rate, end_ts)
        if first[0] != "unknown" and first[0] != second[0]:
            return "unknown", "未知用户", 0.0
        return second

    def identify_speaker(self, audio: np.ndarray, start_ts: float, end_ts: float) -> Tuple[str, str, float]:
        """
        为当前切段识别说话角色。
        返回 (speaker_id, role_name, confidence)。
        """
        embedding = compute_speaker_embedding(audio, self.sample_rate)
        return self._decide_embedding(embedding, start_ts, end_ts, ())

    def _decide_embedding(self, embedding, start_ts, end_ts, views, level_view=None):
        now_ts = time.time()
        unknown = ("unknown", "未知用户", 0.0)
        with self.lock:
            # Profiles belong to the host, switch confirmation to this connection.
            self._load_profiles()
            if embedding is None or not np.all(np.isfinite(embedding)) or np.linalg.norm(embedding) < 1e-8:
                self.pending_count = 0
                self.candidate = None
                return unknown
            if self.registry and self.registry.has_registered_speakers():
                match, score = self.registry.match_embedding(embedding)
                if match and score >= self.medium_confidence_threshold:
                    self.candidate = None
                    supported = bool(views)
                    for view in views:
                        other, value = self.registry.match_embedding(view) if view is not None else (None, -1)
                        supported = supported and other is not None and other["speaker_id"] == match["speaker_id"] and value >= self.medium_confidence_threshold
                    return self._apply_switch_smoothing(match["speaker_id"], match["role_name"], score, supported)
            matches = [(cosine_similarity(embedding, p.centroid), p) for p in self.profiles
                       if p.centroid.shape == embedding.shape]
            matches.sort(key=lambda pair: pair[0], reverse=True)
            score, profile = matches[0] if matches else (-1., None)
            # With a single profile there is no competing voice to establish
            # a margin. Require a strong match before reusing private memory.
            threshold = self.high_confidence_threshold if len(matches) == 1 else self.medium_confidence_threshold
            if len(matches) > 1 and score >= threshold and score - matches[1][0] < 0.10:
                self.pending_count = 0
                self.candidate = None
                return "unknown", "待确认", score
            # For rosters with competitors, accept a whole turn on the calibrated
            # score only when both cropped views independently agree by a margin.
            supported = False
            if views and len(matches) >= 2 and score >= 0.45 and score - matches[1][0] >= 0.10:
                supported = True
                for view in views:
                    if view is None:
                        supported = False
                        break
                    ranked = sorted(((cosine_similarity(view, p.centroid), p.speaker_id)
                                     for _, p in matches), reverse=True)
                    if ranked[0][1] != profile.speaker_id or ranked[0][0] - ranked[1][0] < 0.10:
                        supported = False
                        break
            if (not supported and level_view is not None and len(matches) >= 2
                    and score >= 0.5 and score-matches[1][0] >= 0.13):
                ranked = sorted(((cosine_similarity(level_view, p.centroid), p.speaker_id)
                                 for _, p in matches), reverse=True)
                supported = (ranked[0][1] == profile.speaker_id
                             and ranked[0][0] >= 0.5
                             and ranked[0][0]-ranked[1][0] >= 0.13)
            if profile and (score >= threshold or supported):
                self.candidate = None
                decision = self._apply_switch_smoothing(profile.speaker_id, profile.role_name, score, supported)
                if score >= self.high_confidence_threshold and decision[0] == profile.speaker_id:
                    profile.centroid = normalize_vector((1-self.update_alpha)*profile.centroid + self.update_alpha*embedding)
                    profile.hit_count += 1
                    profile.last_seen_ts = now_ts
                    self._save_profiles(force=True)
                return decision
            # Enroll a novel voice only after two mutually consistent observations.
            self.pending_count = 0
            candidate = getattr(self, "candidate", None)
            if candidate is not None and cosine_similarity(candidate, embedding) >= self.high_confidence_threshold:
                profile = self._create_profile(normalize_vector(candidate + embedding), now_ts)
                self.candidate = None
                self.last_active_speaker_id = None
                return self._apply_switch_smoothing(profile.speaker_id, profile.role_name, 1.0)
            self.candidate = embedding if end_ts - start_ts >= 0.8 else None
            if profile and score >= 0.35:
                return "unknown", "待确认", score
            return unknown


def append_user_message_with_speaker(
    memory: Dict,
    content: str,
    speaker_id: Optional[str] = None,
    role_name: Optional[str] = None,
    speaker_confidence: Optional[float] = None,
):
    """在记忆中写入带说话人元数据的用户消息。"""
    extra_fields = {}
    if speaker_id:
        extra_fields["speaker_id"] = speaker_id
    if role_name:
        extra_fields["speaker_role"] = role_name
        extra_fields["display_role"] = role_name
    if speaker_confidence is not None:
        extra_fields["speaker_confidence"] = float(speaker_confidence)
    append_message(memory, "user", content, **extra_fields)


def build_multi_speaker_input(speaker_turns: List[Dict]) -> str:
    """将多个说话人片段整理为一次结构化用户输入。"""
    lines = []
    for turn in speaker_turns:
        role_name = turn.get("role_name") or "未知角色"
        content = turn.get("content", "").strip()
        if not content:
            continue
        lines.append(f"{role_name}: {content}")
    return "\n".join(lines).strip()


def _resolve_embed_model_path():
    """优先使用本地 embedding 模型路径。"""
    local_path = os.environ.get("BGE_EMBED_MODEL", r"./mod/bge-small-zh-v1.5")
    if os.path.isdir(local_path):
        return local_path
    return "BAAI/bge-small-zh-v1.5"


def _resolve_reranker_model_path():
    """优先使用本地 reranker 模型路径。"""
    local_path = os.environ.get("BGE_RERANKER_MODEL", r"./mod/bge-reranker-v2-m3")
    if os.path.isdir(local_path):
        return local_path
    return "BAAI/bge-reranker-v2-m3"


def _open_rag(device):
    from rag_utils import load_vector_db
    from sentence_transformers import SentenceTransformer, CrossEncoder

    chunks, embeddings, meta = load_vector_db(RAG_VECTOR_DB_DIR)
    encoder_path = meta.get("embed_model") or _resolve_embed_model_path()
    ranker_path = _resolve_reranker_model_path()
    # Load directly in half precision to avoid a transient FP32 copy in VRAM.
    options = {"model_kwargs": {"torch_dtype": torch.float16}} if device and device.startswith("cuda") else {}
    encoder = SentenceTransformer(encoder_path, device=device, **options)
    ranker = CrossEncoder(ranker_path, device=device, **options)
    print(f"[rag] encoder={encoder.device} ranker={ranker.model.device} dtype={ranker.model.dtype} chunks={len(chunks)}")
    return chunks, embeddings, encoder, ranker


def load_rag_resources():
    global rag_initialized, rag_enabled, rag_device
    global rag_chunks_with_source, rag_embeddings, rag_embed_model, rag_reranker
    with rag_lock:
        if rag_initialized:
            return rag_enabled
        requested = os.getenv("COMBOT_RAG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        devices = [requested, "cpu"] if requested.startswith("cuda") else [requested]
        for device in devices:
            try:
                rag_chunks_with_source, rag_embeddings, rag_embed_model, rag_reranker = _open_rag(device)
                rag_device = device
                rag_enabled = True
                break
            except Exception as exc:
                print(f"[rag] loading {device} failed: {exc}")
        rag_initialized = True
        return rag_enabled


def retrieve_rag_context(query: str, top_k: int = RAG_TOP_K, top_n: int = RAG_TOP_N) -> str:
    global rag_device, rag_embed_model, rag_reranker, rag_enabled, rag_chunks_with_source, rag_embeddings
    if not query or not load_rag_resources():
        return ""
    with rag_lock:
        if not rag_enabled:
            return ""
        try:
            return _search_rag(query, top_k, top_n)
        except Exception as exc:
            print(f"[rag] search failed on {rag_device}: {exc}")
            if not rag_device.startswith("cuda"):
                return ""
        try:
            rag_chunks_with_source, rag_embeddings, rag_embed_model, rag_reranker = _open_rag("cpu")
            rag_device = "cpu"
        except Exception as exc:
            rag_enabled = False
            print(f"[rag] CPU fallback unavailable: {exc}")
            return ""
        try:
            return _search_rag(query, top_k, top_n)
        except Exception as exc:
            print(f"[rag] CPU retry failed: {exc}")
            return ""


def _search_rag(query, top_k, top_n):
    q_emb = rag_embed_model.encode([query])
    q_emb = np.array(q_emb, dtype=np.float32)

    if not np.isfinite(q_emb).all():
        raise FloatingPointError("invalid query embedding")
    scores = np.dot(rag_embeddings, q_emb.T).flatten()
    norms = np.linalg.norm(rag_embeddings, axis=1) * np.linalg.norm(q_emb) + 1e-9
    scores = scores / norms
    idx = np.argsort(scores)[::-1][:top_k]

    candidates: List[Tuple[str, str, float]] = []
    for i in idx:
        src, text = rag_chunks_with_source[i]
        candidates.append((src, text, float(scores[i])))

    pairs = [[query, c[1]] for c in candidates]
    rerank_scores = rag_reranker.predict(pairs)
    rerank_scores = np.atleast_1d(rerank_scores)

    if not np.isfinite(rerank_scores).all():
        raise FloatingPointError("invalid reranking scores")
    reranked = list(zip(candidates, rerank_scores))
    reranked.sort(key=lambda x: x[1], reverse=True)
    reranked = [entry for entry in reranked[:top_n] if float(entry[1]) >= 0.35]

    context_lines = []
    for rank, (candidate, score) in enumerate(reranked, 1):
        src, text, _ = candidate
        text = text[:500].strip()
        context_lines.append(f"{rank}. 来源: {src} | 重排分数: {float(score):.4f}\n{text}")

    return "\n\n".join(context_lines)


def _open_whisper(device):
    if device == "cuda" and os.name == "nt" and os.getenv("COMBOT_CUBLAS12_DIR"):
        import ctypes
        folder = os.path.abspath(os.environ["COMBOT_CUBLAS12_DIR"])
        # CT2 uses CUDA 12 while the installed PyTorch uses CUDA 13.
        for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
            ctypes.WinDLL(os.path.join(folder, name))
    precision = "int8" if device == "cpu" else os.getenv("WHISPER_COMPUTE_TYPE", "int8_float16")
    engine = WhisperModel(VOICE_MODEL_PATH, device=device, compute_type=precision)
    if device == "cuda":
        # CT2 resolves cuBLAS on the first encode, after construction succeeds.
        segments, _ = engine.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1,
                                        vad_filter=False, temperature=0., max_new_tokens=4)
        list(segments)
    print(f"[asr] device={engine.model.device} precision={engine.model.compute_type}")
    return engine


def _load_whisper(device):
    try:
        return _open_whisper(device), device
    except Exception as exc:
        if device != "cuda":
            raise
        print(f"[asr] GPU warmup failed, switching to CPU: {exc}")
    return _open_whisper("cpu"), "cpu"


def load_models():
    """加载所有模型（只加载一次）"""
    global models_loaded, tokenizer, model, voice_model, voice_device

    if models_loaded:
        return

    print("=" * 60)
    print("正在加载模型...")
    print("=" * 60)

    # 加载对话模型（使用 transformers 加载方法）
    print(f"📦 加载对话模型: {MODEL_PATH}")
    try:
        # 检查 transformers 版本
        import transformers
        transformers_version = transformers.__version__
        print(f"   当前 transformers 版本: {transformers_version}")

        # Qwen3 需要 transformers >= 4.51.0
        from packaging import version
        if version.parse(transformers_version) < version.parse("4.51.0"):
            print(f"⚠️ 警告: transformers 版本 {transformers_version} 可能不支持 Qwen3")
            print(f"   建议升级到 4.51.0 或更高版本: pip install transformers>=4.51.0")
            print(f"   尝试继续加载...")

        # 使用官方加载方法，自动匹配 tokenizer 和模型
        # Qwen3 需要 trust_remote_code=True 和 local_files_only=True
        print("   正在加载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=True
        )
        print("   正在加载本地权重...")

        # 优化：使用4-bit量化，显著提升推理速度和减少显存占用
        low_bit = os.getenv("COMBOT_QUANTIZATION", "nf4") == "nf4"
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,  # 计算时使用FP16
            bnb_4bit_use_double_quant=True,
        ) if low_bit else None

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto" if low_bit else None,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            quantization_config=bnb_config,  # 使用4-bit量化配置
            trust_remote_code=True,
            local_files_only=True
        )
        # 优化：设置为评估模式，禁用dropout等训练特性，加速推理
        if not low_bit:
            model.to("cuda")
        model.eval()
        print(f"✅ 对话模型加载完成: {'NF4' if low_bit else model.dtype}")
    except KeyError as e:
        if "'qwen3'" in str(e):
            print(f"\n❌ 错误: transformers 版本太旧，不支持 Qwen3 模型")
            print(f"   当前版本: {transformers.__version__}")
            print(f"   需要版本: >= 4.51.0")
            print(f"\n   解决方案:")
            print(f"   1. 升级 transformers: pip install --upgrade transformers>=4.51.0")
            print(f"   2. 或者从源代码安装最新版本: pip install git+https://github.com/huggingface/transformers")
            raise RuntimeError("transformers 版本太旧，请升级到 4.51.0 或更高版本")
        else:
            raise
    except Exception as e:
        print(f"❌ 对话模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 加载语音识别模型（固定使用 CUDA）
    print(f"📦 加载语音识别模型: {VOICE_MODEL_PATH}")

    # 验证 CUDA 可用性
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，但配置要求使用 CUDA。请检查 GPU 驱动和 PyTorch CUDA 支持。")

    print(f"   🚀 使用 CUDA GPU 加速")
    print(f"   设备: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA 版本: {torch.version.cuda}")

    voice_model, voice_device = _load_whisper(os.getenv("WHISPER_DEVICE", "cuda"))
    global mandarin_decoder
    if MEMORY_V2 and os.getenv("COMBOT_MANDARIN_ENABLED") == "1" and mandarin_decoder is None:
        try:
            from mandarin_asr import MandarinDecoder
            mandarin_decoder = MandarinDecoder(os.environ["COMBOT_MANDARIN_PYTHON"],
                                               os.environ["COMBOT_MANDARIN_MODEL"])
            print("[asr] CPU SenseVoice ready, Whisper on standby")
        except Exception as exc:
            print(f"[asr] Mandarin decoder unavailable, using Whisper ({type(exc).__name__})")
    if os.getenv("COMBOT_RAG_DEVICE", "").startswith("cuda"):
        retrieve_rag_context("预热")

    # 加载声纹模型与注册模板库
    try:
        print(f"📦 加载声纹模型: {_resolve_speaker_model_path()}")
        _get_speaker_embedder()
        registry = _get_speaker_registry()
        print(f"声纹模型将在首次使用时加载，已注册角色数: {len(registry.get_speakers())}")
    except Exception as e:
        print(f"⚠️ 声纹模型初始化失败，将在运行时回退到轻量特征: {e}")

    models_loaded = True
    print("=" * 60)
    print("✅ 所有模型加载完成")
    print("=" * 60)


def recv_exact(sock, n):
    """
    工业级 recv_exact：可靠接收指定字节数（硬性要求）
    连接关闭时抛出 ConnectionError，不返回 None
    优化：使用更大的接收缓冲区，减少系统调用次数
    """
    buf = bytearray(n)  # 预分配缓冲区，避免多次内存分配
    view = memoryview(buf)  # 使用memoryview避免复制
    pos = 0

    while pos < n:
        # 优化：尝试一次接收更多数据（最多256KB，减少系统调用）
        chunk_size = min(n - pos, 256 * 1024)
        chunk = sock.recv(chunk_size)
        if not chunk:
            raise ConnectionError("socket closed")
        view[pos:pos + len(chunk)] = chunk
        pos += len(chunk)

    return bytes(buf)


def save_audio(audio_data: np.ndarray, filename: str):
    """保存音頻為 WAV 文件"""
    try:
        sf.write(filename, audio_data, SAMPLE_RATE)
        print(f"✅ 音頻已保存: {filename}")
        return True
    except ImportError:
        # 如果沒有 soundfile，使用 wave 模塊
        try:
            import wave
            # 轉換為 int16
            audio_int16 = (audio_data * FLOAT32_TO_INT16_SCALE).astype(np.int16)

            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit = 2 bytes
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_int16.tobytes())
            print(f"✅ 音頻已保存: {filename}")
            return True
        except Exception as e:
            print(f"❌ 保存音頻失敗: {e}")
            return False
    except Exception as e:
        print(f"❌ 保存音頻失敗: {e}")
        return False


# 常量：避免重复计算
INT16_TO_FLOAT32_SCALE = 1.0 / 32767.0
FLOAT32_TO_INT16_SCALE = 32767.0

# 预编译正则表达式（提升性能）
# 优化：扩展标点符号模式，包括更多中文和英文标点符号
PUNCTUATION_PATTERN = re.compile(r'[。！？，、；：……——\.,!?;:]\s*')
FACT_LINE_CLEANUP_PATTERN = re.compile(r'^[-•\d\s.）) ]+')
WHITESPACE_PATTERN = re.compile(r'\s+')  # 用于清理响应文本


def _transcribe(asr, audio_data):
    segments, _ = asr.transcribe(
        audio_data,
        beam_size=1,  # 优化：从5降到1，大幅提升速度
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=200,  # 优化：从300ms减少到200ms，更快响应（目标<1秒）
            threshold=0.5,
            min_speech_duration_ms=100  # 优化：从200ms减少到100ms（目标<1秒）
        ),
        # 优化：添加更多速度优化参数
        condition_on_previous_text=False,  # 不使用前文上下文，提升速度
        word_timestamps=False,  # 不需要词级时间戳，提升速度
        compression_ratio_threshold=2.4,  # 压缩比阈值，过滤重复
        log_prob_threshold=-1.0,  # 对数概率阈值
        no_speech_threshold=0.6,  # 无语音阈值
        best_of=1,  # 只采样一次，最快速度
        temperature=0.0  # 贪婪解码，最快速度
    )

    # 优化：使用生成器表达式和过滤，减少内存分配
    texts = (segment.text.strip() for segment in segments)
    texts = [t for t in texts if t]  # 过滤空字符串
    result = " ".join(texts) if texts else None

    # 优化：过滤过短的文本（可能是误识别）


    return result


def recognize_audio(audio_data: np.ndarray, verified_short=False) -> Optional[str]:
    global voice_model, voice_device
    if not np.any(audio_data):
        return None
    asr = voice_model
    try:
        text = _transcribe(asr, audio_data)
        if not text and verified_short:
            # Strip only digital zero padding. Keep VAD and decode the unmodified speech.
            trimmed = np.trim_zeros(audio_data)
            if 4800 <= len(trimmed) < len(audio_data):
                text = _transcribe(asr, trimmed)
        return text
    except Exception as exc:
        print(f"[asr] transcription failed: {exc}")
        accelerator_error = any(tag in str(exc).lower() for tag in ("cuda", "cublas", "cudnn"))
        if not accelerator_error:
            return None
    try:
        with voice_fallback_lock:
            if asr is voice_model:
                if voice_device != "cuda":
                    return None
                voice_model = WhisperModel(VOICE_MODEL_PATH, device="cpu", compute_type="int8")
                voice_device = "cpu"
                print("[asr] switched to CPU INT8; retrying current turn")
            fallback = voice_model
        return _transcribe(fallback, audio_data)
    except Exception as exc:
        print(f"[asr] CPU retry failed: {exc}")
        return None


def endpoint_contains_speech(audio):
    from meeting_endpoint import contains_speech
    try:
        return contains_speech(audio)
    except Exception as exc:
        print(f"[endpoint] speech check unavailable: {exc}")
        return True


def chunk_is_silent(chunk: np.ndarray, silence_threshold: float = 0.01) -> bool:
    """
    检测音频块是否为静音（优化版本）

    Args:
        chunk: 音频数据 (float32, 范围 -1.0 到 1.0)
        silence_threshold: 音量阈值，低于此值认为是静音

    Returns:
        True 如果音频块是静音，False 否则
    """
    if len(chunk) == 0:
        return True

    # 使用更高效的 RMS 计算（避免平方根，直接比较平方）
    threshold_sq = silence_threshold * silence_threshold
    rms_sq = np.mean(chunk * chunk)
    return rms_sq < threshold_sq


def merge_local_fragments(turns, audio, sample_rate):
    merged = []
    for turn in turns:
        previous = merged[-1] if merged else None
        if (previous is not None and not previous["overlap"] and not turn["overlap"]
                and previous["speaker"] == turn["speaker"]
                and 0 <= turn["start"] - previous["end"] <= .30
                and min(previous["end"]-previous["start"], turn["end"]-turn["start"]) < 1.6):
            previous["end"] = turn["end"]
            previous["audio"] = audio[int(previous["start"]*sample_rate):int(turn["end"]*sample_rate)]
        else:
            merged.append(dict(turn))
    return merged


def whole_solo_turn(turns, audio, sample_rate, tracker=None):
    """Use complete speech, including ASR margins, for a single local label only."""
    if (not turns or len({t["speaker"] for t in turns}) != 1
            or any(t.get("overlap") or t.get("separation_applied") for t in turns)):
        return None
    if any(not 0 <= t["start"]-p["end"] <= .65 for p,t in zip(turns,turns[1:])):
        return None
    if len(turns)>1 and tracker is not None:
        # Never combine local fragments that already have independent identities.
        ids = {tracker.separated_identity(t["audio"])[0] for t in turns if len(t["audio"]) >= .32*sample_rate}
        ids.discard("unknown")
        if len(ids)>1:
            return [dict(t) for t in turns]
    return [dict(turns[0],start=0.,end=len(audio)/sample_rate,audio=audio)]


def verified_pair(tracker, turns):
    if tracker is None or len(turns) != 2:
        return False
    decisions = [tracker.separated_identity(turn["audio"]) for turn in turns]
    missing = [i for i, decision in enumerate(decisions) if decision[0] == "unknown"]
    if len(missing) == 1 and os.getenv("COMBOT_SHORT_PAIR", "1") == "1":
        index = missing[0]
        recovered = tracker.short_pair_identity(turns[index]["audio"])
        if recovered is not None:
            decisions[index] = recovered
    if any(d[0] == "unknown" for d in decisions) or decisions[0][0] == decisions[1][0]:
        return False
    for turn, decision in zip(turns, decisions):
        turn["verified_identity"] = decision
    return True


def meeting_bank(tracker):
    if tracker is None or os.getenv('COMBOT_WINDOW_PROBE', '1') != '1':
        return {}
    with tracker.lock:
        bank = {p.speaker_id: (p.role_name, p.centroid, getattr(p, 'wespeaker_embedding', None))
                for p in tracker.profiles}
        if tracker.registry:
            for p in tracker.registry.get_speakers():
                bank[p['speaker_id']] = (p['role_name'], p.get('embedding'), p.get('wespeaker_embedding'))
    return {sid: (role, np.asarray(ec), np.asarray(we)) for sid, (role, ec, we) in bank.items()
            if np.shape(ec) == (192,) and np.shape(we) == (256,)
            and np.isfinite(ec).all() and np.isfinite(we).all()}


def window_voice(x, bank):
    # Normalize each channel independently, including quiet speakers.
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6 or len(x) < .45*SAMPLE_RATE:
        return None
    u = x * (.8/peak)
    full = np.pad(u, (0, max(0, 12800-len(u))), mode='reflect')
    ec, we = compute_speaker_embedding(full, SAMPLE_RATE), session_voice_embedding(u)
    if ec is None or we is None:
        return None
    scores = [(cosine_similarity(ec, a), cosine_similarity(we, b), sid)
              for sid, (_, a, b) in bank.items()]
    return agreed_voice(scores, bank)


def agreed_voice(scores, bank):
    if len(scores) < 2:
        return None
    left = max(scores, key=lambda t: t[0])
    right = max(scores, key=lambda t: t[1])
    a, b, sid = left
    if sid != right[2] or min(a, b) < .15:
        return None
    joint = (a+b)/2
    gap = joint - max((p+q)/2 for p,q,name in scores if name != sid)
    if not np.isfinite(joint) or joint < .25 or gap < .08:
        return None
    return sid, bank[sid][0], float(joint)


def simultaneous_streams(streams):
    # Require actual concurrent energy and reject repeated copies of one voice.
    n = min(map(len, streams))//320
    if n < 6:
        return False
    x = np.stack([u[:n*320] for u in streams]).astype(float)
    rms = np.sqrt(np.mean(x.reshape(len(x), n, 320)**2, axis=2))
    active = rms > np.maximum(1e-7, .05*rms.max(axis=1, keepdims=True))
    if np.count_nonzero(active.all(axis=0)) < 6:
        return False
    x /= np.maximum(1e-9, np.linalg.norm(x, axis=1, keepdims=True))
    return np.max(np.abs(x @ x.T - np.eye(len(x)))) < .65


def choose_meeting_window(groups, bank, length, segment):
    import base64
    if len(bank) < 2:
        return None
    choices = []
    for group in groups:
        xs = [np.frombuffer(base64.b64decode(s, validate=True), dtype='<f4') for s in group['streams']]
        if len(xs) not in (2,3) or any(len(x)!=length or not np.isfinite(x).all() for x in xs):
            continue
        if not simultaneous_streams(xs):
            continue
        votes = [window_voice(x, bank) for x in xs]
        known = [v[0] for v in votes if v]
        print('[window_vote]', segment, group['model'], votes, flush=True)
        if len(set(known)) != len(known) or not known:
            continue
        if len(xs)==3 and len(known)<3:
            # A partial triple needs independent speech evidence on the third
            # channel. Do not label it by elimination or expose any history.
            if len(known)!=2 or not group['detected']:
                continue
            from diarize_service import stream_pair_score
            weak = xs[votes.index(None)]
            if stream_pair_score([weak, next(x for x,v in zip(xs,votes) if v)]) < .70:
                continue
        if not group['detected'] and len(known)<2:
            continue
        # Prefer more independently confirmed speakers; MossFormer preserves
        # 16 kHz detail when two candidates have similar evidence.
        quality = sum(v[2] for v in votes if v)/len(known)
        if group['model']=='MossFormer2_SS_16K':
            quality += .04
        if len(xs) > len(known) and len(xs) == 3:
            quality -= .10
        choices.append(((len(known), quality), group['model'], xs, votes))
    if not choices:
        return None
    _, model, xs, votes = max(choices, key=lambda p:p[0])
    print('[window_selected]', segment, model, flush=True)
    return [dict(speaker=f'window_{i}', start=0., end=length/SAMPLE_RATE,
                 overlap=True, separation_applied=True, separation_model=model,
                 verified_identity=v or ('unknown','待确认',0.), audio=x)
            for i,(x,v) in sorted(enumerate(zip(xs,votes)), key=lambda item: item[1][1] is None)]


def diarize_audio_segments(
    audio: np.ndarray,
    sample_rate: int,
    segment_id: str = "",
    scene: str = None,
    tracker=None,
) -> List[Dict]:
    """
    通过 WebSocket 调用独立的分段微服务，返回分段结果。
    如果微服务不可用，则回退为单段单说话人。
    分段微服务同时负责 diarization 和 overlap separation。
    """
    global diarization_warning_logged
    import base64

    if audio is None or len(audio) == 0:
        return []

    fallback = [{"speaker": "SPEAKER_00", "start": 0.0, "end": len(audio) / sample_rate, "overlap": False, "separation_applied": False, "audio": audio}]

    try:
        import asyncio as _aio

        bank = meeting_bank(tracker) if isinstance(tracker, SpeakerTracker) else {}
        plain_count=(voice_windows.eligible_count(tracker) if MEMORY_V2 and len(bank)<2
                     and isinstance(tracker,SpeakerTracker) and os.getenv("COMBOT_WINDOW_PROBE","1")=="1" else 0)
        ecapa_only=plain_count>=2
        async def _call_diarize_service():
            async with websockets.connect(DIARIZE_WS_URL, max_size=50 * 1024 * 1024, open_timeout=5) as ws:
                metadata = json.dumps({"segment_id": segment_id, "sample_rate": sample_rate,
                                       "scene": scene or os.environ.get("COMBOT_SCENE"),
                                       "verify_probe": tracker is not None, "registered": plain_count if ecapa_only else len(bank),
                                       "ecapa_only":ecapa_only})
                await ws.send(metadata)
                audio_bytes = np.asarray(audio, dtype=np.float32).tobytes()
                await ws.send(audio_bytes)
                response_text = await _aio.wait_for(ws.recv(), timeout=30.0)
                return json.loads(response_text)

        loop = None
        try:
            loop = _aio.get_running_loop()
        except RuntimeError:
            pass

        if loop and loop.is_running():
            future = _aio.run_coroutine_threadsafe(_call_diarize_service(), loop)
            result = future.result(timeout=35.0)
        else:
            result = _aio.run(_call_diarize_service())

        if "error" in result:
            raise RuntimeError(result["error"])

        if result.get('candidates') and not ecapa_only:
            try:
                selected = choose_meeting_window(result['candidates'], bank, len(audio), segment_id)
                if selected:
                    return selected
            except Exception as exc:
                print(f"[window_vote] keeping original turns: {exc}", flush=True)
        turns = result.get("turns", [])
        if not turns:
            return fallback

        parsed_turns: List[Dict] = []
        for turn in turns:
            audio_b64 = turn.get("audio_base64", "")
            if audio_b64:
                turn_audio = np.frombuffer(base64.b64decode(audio_b64), dtype=np.float32)
            else:
                turn_audio = np.zeros(0, dtype=np.float32)
            parsed_turns.append({
                "speaker": str(turn.get("speaker", "SPEAKER_00")),
                "start": float(turn.get("start", 0.0)),
                "end": float(turn.get("end", 0.0)),
                "overlap": bool(turn.get("overlap", False)),
                "separation_applied": bool(turn.get("separation_applied", False)),
                "separation_model": turn.get("separation_model"),
                "verify_probe": bool(turn.get("verify_probe")),
                "audio": turn_audio,
            })
        if any(t["verify_probe"] for t in parsed_turns):
            # A provisional pair is emitted only for a single detected solo span.
            start, end = parsed_turns[0]["start"], parsed_turns[0]["end"]
            accepted = verified_pair(tracker, parsed_turns)
            backup = result.get("backup_pair") if os.getenv("COMBOT_PAIR_RETRY", "1")=="1" else None
            if not accepted and backup and len(parsed_turns)==2 and len(backup.get("audio", []))==2:
                alternatives = []
                for original, encoded in zip(parsed_turns, backup["audio"]):
                    wav = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.float32)
                    if wav.shape != original["audio"].shape or not np.isfinite(wav).all():
                        break
                    alternatives.append(dict(original, audio=wav, separation_model=backup["model"]))
                accepted = verified_pair(tracker, alternatives)
                if accepted:
                    parsed_turns = alternatives
            if MEMORY_V2:
                memory_event("pair_check",segment=segment_id,confirmed=bool(accepted),
                             model=parsed_turns[0].get("separation_model"),backup=bool(backup))
            if not accepted:
                parsed_turns = [dict(speaker="SPEAKER_00", start=start, end=end, overlap=False,
                                     separation_applied=False, audio=audio[int(start*sample_rate):int(end*sample_rate)])]
        if os.getenv("COMBOT_TRACK_ID", "1") == "1":
            if MEMORY_V2:
                check_window=(ecapa_only and any(t.get("overlap") and not t.get("verify_probe")
                                                 for t in parsed_turns)
                              and .45<=len(audio)/sample_rate<=5)
                # The fallback is a different object from the unverified input.
                # A sentinel in the input would short circuit reconciliation.
                fallback_turns=parsed_turns
                window_ids=set()
                if check_window:
                    fallback_turns=[dict(stem,verified_identity=voice_windows.UNKNOWN)
                        if stem.get("overlap") or stem.get("separation_applied") else stem
                        for stem in parsed_turns]
                def log_window(**entry):
                    for group in entry.get("groups",()):
                        window_ids.update(s for s in group["ids"] if s and s!="unknown")
                    memory_event("ecapa_window",segment=segment_id,**entry)
                try:
                    # Preserve independently supported concurrent speakers, even
                    # when they happen to pronounce the same short phrase.
                    if check_window:
                        if plain_count>=3 and os.getenv("COMBOT_TRIPLE_REFINE","1")=="1":
                            try:
                                from residual_voice import select as refine
                                taken=refine(result.get("candidates") or [],tracker,audio,sample_rate,
                                      simultaneous_streams,session_voice_embedding,
                                      lambda **v:memory_event("residual_selection",segment=segment_id,**v))
                                if taken:return taken
                            except Exception as exc:
                                memory_event("residual_unavailable",segment=segment_id,reason=type(exc).__name__)
                        selected=voice_windows.choose(
                            result.get("candidates") or [],tracker,len(audio),sample_rate,
                            simultaneous_streams,log_window)
                        if selected:return selected
                    unified=speech_reconcile.reconcile(
                        parsed_turns,audio,sample_rate,tracker,mandarin_decoder,
                        lambda **record:memory_event("overlap_consistency",segment=segment_id,**record),
                        window_ids=window_ids,allow_interior=check_window)
                    if unified is not None:
                        return unified
                    whole = whole_solo_turn(fallback_turns, audio, sample_rate, tracker)
                    if whole is not None:
                        return whole
                except Exception as exc:
                    # Preserve the individual spans on any identity verification failure.
                    memory_event("window_unavailable",segment=segment_id,reason=type(exc).__name__)
                    return fallback_turns
                parsed_turns=fallback_turns
            return merge_local_fragments(parsed_turns, audio, sample_rate)
        return parsed_turns

    except Exception as e:
        if not diarization_warning_logged:
            print(f"⚠️ 分段微服务不可用，已回退到单段处理: {e}")
            diarization_warning_logged = True
        return fallback


def put_queue_drop_oldest(queue_obj: queue.Queue, item, label: str):
    """队列满时丢弃最旧项，再放入新项。"""
    try:
        queue_obj.put_nowait(item)
    except queue.Full:
        try:
            queue_obj.get_nowait()
            print(f"[queue] dropped_oldest: {label}")
        except queue.Empty:
            pass
        try:
            queue_obj.put_nowait(item)
        except queue.Full:
            print(f"⚠️ 队列仍然已满，丢弃新的 {label}")


def get_message_display_role(message: Dict) -> str:
    """获取消息的显示角色名。"""
    if message.get("role") == "assistant":
        return message.get("display_role") or "助手"
    return message.get("speaker_role") or message.get("display_role") or "用户"


def strip_role_prefix(text: str, role_label: str) -> str:
    """移除内容中已存在的角色前缀，避免重复注入。"""
    if not text:
        return ""
    bracket_prefix = f"[{role_label}] "
    colon_prefix = f"{role_label}: "
    if text.startswith(bracket_prefix):
        return text[len(bracket_prefix):].strip()
    if text.startswith(colon_prefix):
        return text[len(colon_prefix):].strip()
    legacy_bracket_match = re.match(r"^\[(用户[A-Z]|\d+|用户\d+|角色[一二三四五六七八九十\d]+)\]\s*", text)
    if legacy_bracket_match:
        return text[legacy_bracket_match.end():].strip()
    legacy_colon_match = re.match(r"^(用户[A-Z]|\d+|用户\d+|角色[一二三四五六七八九十\d]+)[:：]\s*", text)
    if legacy_colon_match:
        return text[legacy_colon_match.end():].strip()
    return text


def build_messages(system_prompt, memory, rag_context: str = "", current_speaker_id: Optional[str] = None):
    """构建对话消息（优化版本）"""
    # 优化：预分配列表大小，减少扩容
    messages = [{"role": "system", "content": system_prompt}]

    # 优化：使用列表推导式，减少字符串拼接
    facts = memory.get("facts")
    if facts:
        facts_text = "已知长期事实：\n" + "\n".join(f"- {f}" for f in facts)
        messages.append({"role": "system", "content": facts_text})

    summary = memory.get("summary")
    if summary:
        messages.append({"role": "system", "content": f"以下是之前对话的摘要：{summary}"})

    speaker_map = memory.get("speaker_map") or {}
    if speaker_map:
        speaker_map_text = "当前已知角色映射：\n" + "\n".join(
            f"- {speaker_id} = {role_name}" for speaker_id, role_name in speaker_map.items()
        )
        messages.append({"role": "system", "content": speaker_map_text})

    speaker_facts = memory.get("speaker_facts") or {}
    if current_speaker_id and speaker_facts.get(current_speaker_id):
        role_facts = speaker_facts[current_speaker_id]
        role_name = speaker_map.get(current_speaker_id, "当前说话人")
        role_fact_text = "当前说话人相关事实：\n" + "\n".join(f"- {fact}" for fact in role_facts)
        messages.append({"role": "system", "content": f"{role_name}。\n{role_fact_text}"})

    if rag_context:
        messages.append({
            "role": "system",
            "content": (
                "以下是与当前问题相关的检索资料，请优先依据这些内容回答；"
                "若资料不足请明确说明，不要编造。\n\n" + rag_context
            )
        })

    recent_messages = memory.get("recent_messages", [])
    for msg in recent_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        display_role = get_message_display_role(msg)
        if role == "user":
            clean_content = strip_role_prefix(content, display_role)
            messages.append({"role": "user", "content": f"{display_role}: {clean_content}"})
        else:
            messages.append({"role": "assistant", "content": content})


    return messages


def generate_summary(old_messages, tokenizer, model):
    """将旧对话总结成摘要"""
    # 优化：使用列表join代替字符串拼接
    prompt_parts = ["请简要总结以下对话，保留关键信息：\n\n"]
    for msg in old_messages:
        role = get_message_display_role(msg)
        content = msg.get("content", "")
        if msg.get("role") == "user":
            content = strip_role_prefix(content, role)
        prompt_parts.append(f"{role}: {content}\n")
    prompt_parts.append("\n摘要：")
    summary_prompt = "".join(prompt_parts)

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": summary_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 优化：直接指定设备，避免额外的to()调用
    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        max_time=28,
        do_sample=True,
        temperature=0.5,
        top_p=0.9,
        use_cache=True  # 优化：启用KV cache
    )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")


def trim_summary(summary: str, tokenizer, max_tokens: int = 300) -> str:
    """限制摘要的 token 数量"""
    tokens = tokenizer.encode(summary, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return summary
    trimmed_tokens = tokens[:max_tokens]
    return tokenizer.decode(trimmed_tokens, skip_special_tokens=True)


# Output workers use one ordered stream per client connection.
from tts_output import SpeechOutput

_outputs = {}
_output_lock = threading.Lock()


def send_text_to_tts_service(text, conn=None, client_id=None):
    if not conn or not text.strip():
        return
    with _output_lock:
        output = _outputs.get(conn)
        if output is None:
            output = _outputs[conn] = SpeechOutput(conn, TTS_WS_URL, SAMPLE_RATE)
    # Do not hold the global connection registry lock while waiting for space.
    return output.submit(text)


def extract_facts(messages, tokenizer, model):
    """从对话中提取长期不变的事实（如身份、目标、环境）"""
    # 优化：使用列表join代替字符串拼接
    prompt_parts = ["请从以下对话中提取【长期不变的事实】(如身份、目标、环境)。如果没有,返回空。\n\n"]
    for m in messages:
        role = get_message_display_role(m)
        content = m.get("content", "")
        if m.get("role") == "user":
            content = strip_role_prefix(content, role)
        prompt_parts.append(f"{role}: {content}\n")
    prompt_parts.append("\n事实列表:")
    prompt = "".join(prompt_parts)

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    # 优化：直接指定设备，避免额外的to()调用
    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=128, max_time=28, use_cache=True)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    result = tokenizer.decode(output_ids, skip_special_tokens=True)
    # 提取事实列表，去除每行的列表符号（优化：使用预编译正则表达式）
    facts = []
    for line in result.splitlines():
        line = FACT_LINE_CLEANUP_PATTERN.sub('', line.strip())
        if line:
            facts.append(line)
    return facts


def load_memory_empty():
    return {"recent_messages": [], "facts": [], "speaker_map": {}, "speaker_facts": {}}


def private_rank(memory, path, speaker, query):
    with rag_lock:
        if not load_rag_resources():
            raise RuntimeError("Embedding and reranking models unavailable")
        return dialogue_rag.recall(memory, path, speaker, query, rag_embed_model, rag_reranker)


def process_conversation_streaming(
    user_input: str,
    client_id: str,
    conn=None,
    speaker_id: Optional[str] = None,
    role_name: Optional[str] = None,
    speaker_confidence: Optional[float] = None,
    speaker_turns: Optional[List[Dict]] = None,
    shared_reply: bool = False,
):
    """
    处理多轮对话（流式输出，遇到标点符号就发送给TTS）

    关键优化：TTS 异步排队，不阻塞推理线程
    - LLM token 流式生成
    - 多人同段先播首个分句，后续整句交给 TTS，单人保留原有的标点切分
    - TTS 排队处理，不阻塞接收线程
    - 实现：Whisper完成 → LLM token流出 → TTS排队（不阻塞接收）
    """
    if speaker_turns:
        return "\n".join(process_conversation_streaming(
            turn["content"], client_id, conn, turn.get("speaker_id"), turn.get("role_name"),
            turn.get("speaker_confidence")) for turn in speaker_turns if turn.get("content"))
    host = client_id.rsplit(":", 1)[0]
    path = speaker_memory_path(host, speaker_id) if speaker_id and speaker_id != "unknown" else None
    if MEMORY_V2 and (getattr(voice_context,"clarify_polarity",False)
                      or getattr(voice_context,"clarification",None)):
        # A clipped question or disputed polarity cannot read or write history.
        path=None
    mode = memory_mode(host)
    if path and MEMORY_V2:
        if mode not in personal_memory.STRATEGIES:
            raise ValueError("Invalid memory strategy")
        path = path.parent.with_name("memories_v2_" + mode) / path.name
    elif path and mode != "summary":
        path = path.parent.with_name("memories_" + mode) / path.name
    lock = memory_locks[hash(path) % len(memory_locks)] if path else threading.Lock()
    with lock:
        try:
            memory = load_memory(path) if path else load_memory_empty()
            if path and MEMORY_V2:
                personal_memory.validate_scope(memory, path, speaker_id, mode)
        except (ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
            if not MEMORY_V2:
                raise
            memory_event("scope_denied",sid=speaker_id,reason=type(exc).__name__)
            path = None
            memory = load_memory_empty()
        memory["_mode"] = mode
        args = (user_input, client_id, conn, speaker_id, role_name, speaker_confidence, memory, path)
        return _reply(*args, shared_reply=True) if shared_reply else _reply(*args)


# Keep clauses together for shared playback. Do not split decimal points or role tags.
FIRST_CLAUSE = re.compile(r"[，；。！？!?]|[,;]\s|\.(?=\s)")
SHARED_END = re.compile(r"[。！？!?]+|\.(?=\s)")
SPEAKER_PREFIX = re.compile(r"^\s*(?:spk_\d+|参会者\d+)\s*[:：]\s*", re.IGNORECASE)


def _reply(user_input, client_id, conn, speaker_id, role_name, speaker_confidence, memory, path,
           shared_reply=False):
    mode = memory.get("_mode", MEMORY_MODE)
    private_start = time.perf_counter()
    evidence = personal_memory.prepare(memory,path,speaker_id,mode,user_input,private_rank) if MEMORY_V2 else None
    private_time = time.perf_counter()-private_start
    continuation = False
    if (MEMORY_V2 and path and getattr(voice_context,"adjacent",False)
            and len(memory["recent_messages"])>=2 and not evidence.direct):
        prev = memory["recent_messages"][-2]
        continuation = (prev.get("speaker_id")==speaker_id and fact_fields.incomplete(prev["content"])
                        and fact_fields.value_ok(fact_fields.clean(user_input))
                        and not fact_fields.parse_statement(user_input))
    if path:
        memory["speaker_map"][speaker_id] = role_name
    append_user_message_with_speaker(memory, user_input, speaker_id, role_name, speaker_confidence)
    if continuation:
        memory["recent_messages"][-1]["continuation_of"] = memory.get("turn_count", 0)
    memory["turn_count"] = memory.get("turn_count", 0) + 1
    # 统计用户轮数
    user_rounds = sum(1 for m in memory["recent_messages"] if m["role"] == "user")

    # 低频提取事实（例如每20轮调用一次）
    if not MEMORY_V2 and mode == "summary" and path and memory["turn_count"] % FACT_EXTRACTION_INTERVAL == 0:
        print(f"📊 提取长期事实（第 {memory['turn_count']} 轮）...")
        fact_source = list(memory["recent_messages"])
        if memory.get("summary"):
            fact_source.insert(0, {"role": "system", "content": memory["summary"]})
        new_facts = extract_facts(fact_source, tokenizer, model)
        # 只添加新的事实，避免重复
        for f in new_facts:
            if f not in memory["facts"]:
                memory["facts"].append(f)
        memory["speaker_facts"][speaker_id] = list(memory["facts"])
        if new_facts:
            print(f"✅ 提取到 {len(new_facts)} 个新事实")

    # 当超过阈值时，生成摘要并压缩
    if not MEMORY_V2 and mode == "summary" and user_rounds > SUMMARY_TRIGGER_ROUNDS:
        print(f"📝 对话历史过长（{user_rounds} 轮），正在生成摘要...")
        history = memory["recent_messages"][:-3]
        if memory.get("summary"):
            history = [{"role": "system", "content": memory["summary"]}, *history]
        memory["summary"] = trim_summary(generate_summary(history, tokenizer, model), tokenizer, max_tokens=256)
        # 只保留最近2轮对话，其余压缩到摘要中
        memory["recent_messages"] = memory["recent_messages"][-3:]
        print(f"✅ 摘要已生成：{memory['summary'][:100]}...\n")


    # 构建消息（加入RAG检索上下文）
    rag_context = retrieve_rag_context(user_input)
    messages = build_messages(
        SYSTEM_PROMPT,
        memory,
        rag_context=rag_context,
        current_speaker_id=speaker_id,
    )

    hits = []
    retrieval_error = None
    private_start = time.perf_counter()
    if MEMORY_V2:
        evidence.augment(messages,anonymous=not path)
        hits,retrieval_error = evidence.hits,evidence.error
    elif mode == "personal_rag" and path and memory.get("turn_archive"):
        try:
            with rag_lock:
                if not load_rag_resources():
                    raise RuntimeError("Embedding and reranking models unavailable")
                hits = dialogue_rag.recall(memory, path, speaker_id, user_input,
                                           rag_embed_model, rag_reranker)
            dialogue_rag.insert_recall(messages, hits)
        except Exception as exc:
            retrieval_error = type(exc).__name__
            print(f"[private recall] recent turns only ({retrieval_error})")
    private_ms = (time.perf_counter()-private_start+(private_time if MEMORY_V2 else 0))*1000
    if shared_reply:
        # Put the speaking budget next to this turn, after retrieved context and history.
        messages.insert(-1, {"role": "system", "content": (
            "现在多人正等待语音回复。仅用一句简短中文直接回答当前用户，尽量在十五个字以内。"
            "听不清时只问一句澄清问题。不要复述原话、添加角色标签或展开追问。"
        )})

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)

    memory_event("prompt", mode=mode, sid=speaker_id, confidence=float(speaker_confidence or 0),
                 persist=path is not None, local_turn=memory["turn_count"],
                 recent=memory["recent_messages"][:-1], summary=evidence.summary if MEMORY_V2 else memory.get("summary",""),
                 evidence=evidence.trace() if MEMORY_V2 else None, owner=path.stem if path else None,
                 facts=memory["facts"], hits=hits, archive=len(memory.get("turn_archive", [])),
                 private_ms=private_ms, retrieval_error=retrieval_error, public=rag_context,
                 messages=messages, tokens=int(model_inputs["input_ids"].shape[-1])
                 if "input_ids" in model_inputs else None)
    # 创建流式输出器
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=30)

    generation_kwargs = {
        **model_inputs,
        "max_new_tokens": 256,  # 修复：增加到256，确保完整输出（32太小导致截断）
        "do_sample": False,  # 优化：使用贪婪解码（最快速度），不采样
        "repetition_penalty": 1.05,  # 优化：从1.1降低到1.05，减少计算开销
        "streamer": streamer,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id  # 添加：明确指定EOS token，让模型自然结束
    }

    live_guard=LiveGuard() if MEMORY_V2 else None
    if live_guard is not None:
        from transformers import StoppingCriteriaList
        generation_kwargs["stopping_criteria"]=StoppingCriteriaList([live_guard.stopping])
    # 优化：使用torch.no_grad()加速推理，禁用梯度计算
    stream_started = time.monotonic()

    def generate_with_no_grad():
        try:
            with generation_lock, torch.no_grad():
                model.generate(**generation_kwargs, max_time=28)
        except Exception as exc:
            print(f"[{client_id}] generation failed: {exc}")
            streamer.end()

    generation_thread = threading.Thread(target=generate_with_no_grad, daemon=True)
    generation_thread.start()

    # 多人同段先发首个分句，后续按整句排队。
    echo = fact_fields.explicit_echo(user_input) if MEMORY_V2 else None
    unverified_write = MEMORY_V2 and not path and bool(fact_fields.parse_statement(user_input))
    clarify_polarity=MEMORY_V2 and getattr(voice_context,"clarify_polarity",False)
    clarification=getattr(voice_context,"clarification",None) if MEMORY_V2 else None
    buffered_recall = MEMORY_V2 and (evidence.direct or echo is not None or unverified_write or clarify_polarity or clarification)
    current_chunk = ""
    response_parts = []
    boundary = FIRST_CLAUSE if shared_reply else PUNCTUATION_PATTERN

    def speak(chunk):
        phrase = chunk.strip()
        if live_guard is not None and not buffered_recall:
            phrase=live_guard.consider(phrase)
            if not phrase:return
        # A standalone protocol label must not occupy a synthesis slot before the answer.
        if not phrase or SPEAKER_PREFIX.fullmatch(phrase):
            return
        if shared_reply and not any(ch.isalnum() for ch in phrase):
            return
        print(f"💬 [{client_id}] LLM输出: {phrase}")
        if conn:
            accepted=send_text_to_tts_service(phrase, conn=conn, client_id=client_id)
            if accepted is False and live_guard is not None:
                live_guard.cancel("output_unavailable")
                memory_event("tts_rejected",sid=speaker_id,characters=len(phrase))
                return
        if live_guard is not None:
            live_guard.mark_accepted(phrase)

    try:
        for new_text in streamer:
            if not new_text or (live_guard is not None and live_guard.stop.is_set()):
                continue
            if not response_parts:
                print(f"[{client_id}] llm_first_token_ms={1000*(time.monotonic()-stream_started):.1f}")
            current_chunk += new_text
            response_parts.append(new_text)
            if buffered_recall:
                continue
            if shared_reply:
                current_chunk = SPEAKER_PREFIX.sub("", current_chunk)
            while match := boundary.search(current_chunk):
                phrase = current_chunk[:match.end()]
                current_chunk = current_chunk[match.end():]
                speak(phrase)
                if shared_reply and any(ch.isalnum() for ch in phrase):
                    boundary = SHARED_END
    except Exception as exc:
        print(f"[{client_id}] stream interrupted: {exc}")
    if not buffered_recall:
        speak(current_chunk)

    # 等待生成线程完成
    generation_thread.join(timeout=0.2)

    # 构建完整响应
    full_response = "".join(response_parts)
    content = WHITESPACE_PATTERN.sub(' ', full_response.strip())

    if shared_reply:
        content = SPEAKER_PREFIX.sub("", content)
        if not any(ch.isalnum() for ch in content):
            content = ""
    if buffered_recall:
        draft = content
        if clarify_polarity:
            content,reason="没听清肯定还是否定，请再说一遍。","clarify_polarity"
        elif clarification:
            content,reason="没听清完整问题，请再说一遍。",clarification
        elif unverified_write:
            content,reason = "身份未确认，未保存。","unconfirmed_write"
        elif echo is not None:
            if fact_fields.clean(draft)==echo:
                content,reason=draft,"verbatim_echo"
            else:
                content,reason=echo+"。","restored_literal"
        else:
            content,reason = fact_fields.validate_answer(draft,evidence.support,anonymous=not path)
        speak(content)
    if live_guard is not None and live_guard.changed:
        memory_event("stream_guard",sid=speaker_id,reason=live_guard.reason or "protocol_cleanup",
                     labels=live_guard.suppressed_labels,accepted=len(live_guard.accepted),
                     generated_length=len(full_response))
        # Never retain rejected chunks or a loop as the assistant's history.
        content=live_guard.text()
    if not content:
        refused=live_guard is not None and live_guard.reason=="output_unavailable"
        content = "本次未能播报。" if refused else "这次没能回答，请再说一次。"
        if conn and not refused:
            if send_text_to_tts_service(content, conn, client_id) is False:
                content="本次未能播报。"
    if buffered_recall:
        if live_guard.reason=="output_unavailable":reason="output_unavailable"
        memory_event("answer_check",sid=speaker_id,draft=draft,final=content,reason=reason)

    # 打印LLM完整输出
    print(f"💬 [{client_id}] LLM完整输出: {content}")

    # 添加助手响应到记忆
    if MEMORY_V2:
        append_message(memory, "assistant", content, speaker_id=speaker_id)
    else:
        append_message(memory, "assistant", content)
    if path:
        if mode == "personal_rag" or (MEMORY_V2 and mode == "summary"):
            dialogue_rag.archive_completed(memory, path, speaker_id)
        elif mode == "fixed":
            memory["recent_messages"] = memory["recent_messages"][-2 * dialogue_rag.KEEP_TURNS:]
        save_memory(memory, path)
        if MEMORY_V2 and mode in ("personal_rag", "summary"):
            try:
                queued = personal_memory.worker.update(path,speaker_id,memory)
                memory_event("summary_queued",sid=speaker_id,queued=queued,turn=memory["turn_count"])
            except Exception as exc:
                memory_event("summary_skipped",sid=speaker_id,reason=type(exc).__name__)

    return content


def process_conversation(user_input: str, client_id: str) -> str:
    """处理多轮对话（非流式，保持向后兼容）"""
    return process_conversation_streaming(user_input, client_id, conn=None)


def _transcribe_turn(task):
    short = task.verified_identity is not None and len(task.audio) <= SAMPLE_RATE * 1.2
    started = time.perf_counter()
    if MEMORY_V2 and os.getenv("COMBOT_MANDARIN_ENABLED")=="1":
        text,detail = mandarin_pipeline.transcribe(task,mandarin_decoder,recognize_audio,
                                                   model,tokenizer,generation_lock)
        task.clarify_polarity=detail.get("review")=="clarify_polarity"
        task.clarification=detail.get("clarification")
        if (getattr(task,"refined_voice",False) and text and not task.clarification
                and not task.clarify_polarity and not fact_fields.memory_request(text)
                and not fact_fields.explicit_echo(text)
                and re.match(r"^(我|本人的|自己的)",fact_fields.clean(text))
                and not re.search(r"记住|记下|更正|记录|改成|更新|建议|推荐|帮我|怎么|如何|为什么",text)):
            # A clipped overlapping first-person phrase must not retrieve
            # history or silently become a new personal statement.
            task.clarification="unresolved_overlap"
            detail["clarification"]=task.clarification
        memory_event("asr_detail",segment=task.segment_id,order=task.order_index,**detail)
    else:
        text = recognize_audio(task.audio, verified_short=short)
    if MEMORY_V2 and text and not speech_reconcile.require_words(text):
        memory_event("nonverbal_suppressed",segment=task.segment_id,order=task.order_index)
        text=None
    print(f"[asr] segment={task.segment_id} order={task.order_index} elapsed_ms={1000*(time.perf_counter()-started):.1f}")
    return text


def _recognized_turns(turns, done):
    """Overlap the next stem's ASR with the current reply. Keep memory and audio in FIFO order."""
    pending = None
    future = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="OverlapASR") as worker:
        while pending is not None or not done.is_set() or not turns.empty():
            if pending is None:
                try:
                    task = turns.get(timeout=.02)
                except queue.Empty:
                    continue
            else:
                task, pending = pending, None
            if not isinstance(task, SpeakerTurnTask):
                continue
            try:
                text = future.result() if future is not None else _transcribe_turn(task)
            except Exception as exc:
                print(f"[asr] turn {task.segment_id}/{task.order_index} failed: {exc}")
                text = None
            future = None
            if task.shared_reply and text and text.lower() not in EXIT_COMMANDS:
                try:
                    pending = turns.get_nowait()
                except queue.Empty:
                    pass
                if (isinstance(pending, SpeakerTurnTask) and pending.shared_reply
                        and pending.segment_id == task.segment_id
                        and (pending.start_ts, pending.end_ts) == (task.start_ts, task.end_ts)):
                    future = worker.submit(_transcribe_turn, pending)
            yield task, text


def handle_client(conn, addr):
    """
    处理客户端连接（双线程架构：接收线程 + 推理线程）
    关键优化：socket recv 线程永远不能被 Whisper / TTS 卡住
    """
    client_id = f"{addr[0]}:{addr[1]}"
    print(f"🎧 客户端连接: {client_id}")

    # 网络优化：为客户端连接设置TCP选项（提升传输速度）
    try:
        # 关闭Nagle算法（减少延迟）
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # 增大接收缓冲区（提升吞吐量）- 优化：从256KB增加到1MB
        recv_buf_size = 1024 * 1024  # 1MB
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, recv_buf_size)
        # 增大发送缓冲区（提升吞吐量）- 优化：添加发送缓冲区设置
        send_buf_size = 1024 * 1024  # 1MB
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, send_buf_size)
        print(f"✅ [{client_id}] 已优化TCP设置（TCP_NODELAY, SO_RCVBUF=1MB, SO_SNDBUF=1MB）")
    except Exception as e:
        print(f"⚠️ [{client_id}] 设置TCP选项失败: {e}")

    profile_file_key = addr[0].replace(".", "_").replace(":", "_")
    profile_store_path = os.path.join(SPEAKER_PROFILE_DIR, f"{profile_file_key}.json")
    registry = _get_speaker_registry()
    speaker_tracker = SpeakerTracker(
        sample_rate=SAMPLE_RATE,
        switch_confirm_windows=2,
        profile_store_path=profile_store_path,
        registry=registry,
        high_confidence_threshold=registry.high_confidence_threshold,
        medium_confidence_threshold=registry.medium_confidence_threshold,
    )

    # 停顿检测参数（优化：预计算常量，减少延迟）
    SILENCE_THRESHOLD = 0.01  # 音量阈值
    SILENCE_THRESHOLD_SQ = SILENCE_THRESHOLD * SILENCE_THRESHOLD  # 预计算平方值
    SILENCE_DURATION = float(os.getenv("COMBOT_ENDPOINT_MS", "100")) / 1000  # 静音持续时间（秒）- 优化：从0.2秒减少到0.1秒，快速响应（目标<1秒）
    MIN_AUDIO_LENGTH = 0.1  # 最小音频长度（秒）才进行识别 - 优化：从0.2秒减少到0.1秒（目标<1秒）
    MIN_AUDIO_SAMPLES = int(MIN_AUDIO_LENGTH * SAMPLE_RATE)  # 预计算最小样本数

    # 注意：已取消音频长度上限触发，只使用静音检测触发

    # 两级流水线：
    # 1. raw_segment_queue: 静音粗切后的混合音频段
    # 2. speaker_turn_queue: 分人后的单说话人片段
    raw_segment_queue = queue.Queue(maxsize=10)
    speaker_turn_queue = queue.Queue(maxsize=30)

    # 控制标志
    running = threading.Event()
    running.set()

    # 音频缓冲区（使用列表收集，避免O(n²)的concatenate）
    audio_chunks = []  # list of np.ndarray
    total_samples = 0
    buffer_lock = threading.Lock()
    # 优化：添加最后发送时间，避免频繁发送

    segment_start_ts = time.time()
    segment_counter = 0

    # 自動保存音頻緩衝區（獨立於識別緩衝區）
    save_audio_chunks = []  # list of np.ndarray
    save_audio_lock = threading.Lock()
    file_counter = 0  # 文件計數器

    stop_saving = threading.Event()

    def flush_recording():
        nonlocal file_counter
        with save_audio_lock:
            chunks = list(save_audio_chunks)
            save_audio_chunks.clear()
        if chunks:
            file_counter += 1
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"audio_{client_id.replace(':', '_')}_{stamp}_{file_counter}.wav"
            save_audio(np.concatenate(chunks), os.path.join(SAVE_DIR, filename))

    def auto_save_worker():
        while not stop_saving.wait(AUTO_SAVE_INTERVAL):
            flush_recording()

    # 啟動自動保存線程
    save_thread = threading.Thread(target=auto_save_worker, daemon=True)
    save_thread.start()

    def recv_loop():
        """Thread A: 接收线程 - 只负责 recv + silence 检测 + 切段"""
        nonlocal audio_chunks, total_samples, segment_start_ts, segment_counter

        # 热路径优化：减少 time.time() 调用频率
        # 只在需要检查静音持续时间时才调用，避免每次循环都调用
        silent_samples = 0
        endpoint = None
        if os.getenv("COMBOT_FIX_ENDPOINT", "1") == "1":
            from meeting_endpoint import MeetingEndpoint
            pause = SILENCE_DURATION
            if os.getenv("COMBOT_TRACK_ID", "1") == "1" and pause >= .30:
                pause = min(pause + .20, max(.65, pause))
            if MEMORY_V2:
                pause = min(1.5,max(.25,float(os.environ.get("COMBOT_TURN_END_MS", "650"))/1000))
                protect=(os.getenv("COMBOT_TRIPLE_REFINE","1")=="1"
                         and voice_windows.eligible_count(speaker_tracker)>=3)
                endpoint = MeetingEndpoint(SAMPLE_RATE,pause,deep_quiet_s=pause,protect_tail=protect)
            else:
                endpoint = MeetingEndpoint(SAMPLE_RATE, pause)
        stream_origin = None
        preview = None
        if (endpoint is not None and MEMORY_V2 and mandarin_decoder is not None and
                os.getenv("COMBOT_ASR_PREVIEW") == "1"):
            from preview_asr import Preview
            preview = Preview(mandarin_decoder)

        def enqueue_segment(relative_start, audio):
            nonlocal segment_counter
            segment_counter += 1
            start = stream_origin + relative_start / SAMPLE_RATE
            task = RawMixedSegmentTask(audio, start, start + len(audio)/SAMPLE_RATE,
                                       f"{client_id}-{segment_counter:06d}")
            if preview is not None:
                task.preview = preview.take(relative_start, audio)
                memory_event("speculative_asr",segment=task.segment_id,accepted=task.preview is not None,
                             submitted=preview.count,discarded=preview.discarded)
                preview.count=preview.discarded=0
            put_queue_drop_oldest(raw_segment_queue, task, "混合音频段")


        try:
            print(f"📥 [{client_id}] 接收线程启动")
            while running.is_set():
                # 接收音频数据（使用工业级 recv_exact）
                try:
                    header = recv_exact(conn, 4)
                except (ConnectionError, BrokenPipeError, ConnectionResetError, OSError) as e:
                    # 错误日志保留，但不在热路径中
                    print(f"⚠️ [{client_id}] 接收长度头时连接断开: {e}")
                    break

                length = struct.unpack(">I", header)[0]

                if length == 0:
                    continue
                if length > 10 * 1024 * 1024:  # 限制最大 10MB
                    print(f"⚠️ [{client_id}] 数据包过大: {length} 字节，断开连接")
                    break

                try:
                    payload = recv_exact(conn, length)
                except (ConnectionError, BrokenPipeError, ConnectionResetError, OSError) as e:
                    print(f"⚠️ [{client_id}] 接收数据时连接断开: {e}")
                    break

                # 解碼音頻數據（int16 bytes -> float32 numpy array）
                try:
                    # 檢查1：PCM 16bit對齊（每個int16樣本2字節）
                    if len(payload) % 2 != 0:
                        print(f"⚠️ [{client_id}] PCM邊界破壞：音頻數據長度不是2的倍數 ({len(payload)} 字節)")
                        # 丟棄最後一個字節，確保16bit對齊
                        payload = payload[:-1]
                        if len(payload) == 0:
                            continue
                        print(f"   已修正：丟棄1字節，當前長度: {len(payload)}")

                    # 檢查2：確保數據類型一致（int16，2字節/樣本）
                    if len(payload) < 2:
                        print(f"⚠️ [{client_id}] 數據太短，無法解碼（至少需要2字節）")
                        continue

                    # 解碼：bytes → int16 → float32
                    audio_int16 = np.frombuffer(payload, dtype=np.int16)
                    audio_chunk = audio_int16.astype(np.float32, copy=False) * INT16_TO_FLOAT32_SCALE

                    # 檢查3：驗證採樣率和通道數一致性
                    if len(audio_chunk) == 0:
                        continue

                    # 驗證數據範圍（float32應該在-1.0到1.0之間）
                    if np.any(np.abs(audio_chunk) > 1.5):  # 允許一些誤差
                        print(f"⚠️ [{client_id}] 音頻數據範圍異常，可能存在編碼問題")

                except Exception as e:
                    print(f"⚠️ [{client_id}] 解碼音頻數據失敗: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

                with save_audio_lock:
                    save_audio_chunks.append(audio_chunk)
                if endpoint is not None:
                    if stream_origin is None:
                        stream_origin = time.time() - len(audio_chunk) / SAMPLE_RATE
                    for start, segment in endpoint.feed(audio_chunk):
                        enqueue_segment(start, segment)
                    if preview is not None:
                        preview.update(endpoint)
                    continue
                # Use audio time, including when an entire TCP frame arrives in one recv.
                for offset in range(0, len(audio_chunk), SAMPLE_RATE // 100):
                    frame = audio_chunk[offset:offset + SAMPLE_RATE // 100]
                    silent = chunk_is_silent(frame, SILENCE_THRESHOLD)
                    if not audio_chunks and silent:
                        continue
                    if not audio_chunks:
                        segment_start_ts = time.time()
                    audio_chunks.append(frame)
                    total_samples += len(frame)
                    silent_samples = silent_samples + len(frame) if silent else 0
                    if silent_samples < int(SAMPLE_RATE * SILENCE_DURATION) and total_samples < SAMPLE_RATE * 30:
                        continue
                    if total_samples - silent_samples >= MIN_AUDIO_SAMPLES:
                        segment_counter += 1
                        task = RawMixedSegmentTask(np.concatenate(audio_chunks), segment_start_ts,
                                                   segment_start_ts + total_samples / SAMPLE_RATE,
                                                   f"{client_id}-{segment_counter:06d}")
                        put_queue_drop_oldest(raw_segment_queue, task, "混合音频段")
                    audio_chunks.clear()
                    total_samples = silent_samples = 0

        except Exception as e:
            print(f"❌ [{client_id}] 接收线程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if endpoint is not None:
                for start, segment in endpoint.flush():
                    enqueue_segment(start, segment)
            if preview is not None:
                preview.close()
            # 处理剩余缓冲区内容
            with buffer_lock:
                if total_samples > 0:
                    full_audio = np.concatenate(audio_chunks)
                    final_end_ts = segment_start_ts + total_samples / SAMPLE_RATE
                    segment_counter += 1
                    put_queue_drop_oldest(raw_segment_queue, RawMixedSegmentTask(
                        audio=full_audio,
                        start_ts=segment_start_ts,
                        end_ts=final_end_ts,
                        segment_id=f"{client_id}-{segment_counter:06d}",
                    ), "混合音频段")
            stop_saving.set()
            save_thread.join()
            flush_recording()
            running.clear()
            print(f"📥 [{client_id}] 接收线程结束")

    diarize_done = threading.Event()

    def diarize_loop():
        """Thread B: 将混合音频拆成多个说话人片段。"""
        try:
            print(f"🧩 [{client_id}] 分人线程启动")
            while running.is_set() or not raw_segment_queue.empty():
                try:
                    mixed_task = raw_segment_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                except TimeoutError:
                    continue

                if os.getenv("COMBOT_FIX_ENDPOINT", "1") == "1" and not endpoint_contains_speech(mixed_task.audio):
                    continue
                perception_started = time.monotonic()
                turns = diarize_audio_segments(
                    mixed_task.audio,
                    SAMPLE_RATE,
                    segment_id=mixed_task.segment_id,
                    tracker=speaker_tracker,
                )
                if not turns:
                    fallback_audio = mixed_task.audio
                    turns = [{
                        "speaker": "SPEAKER_00",
                        "start": 0.0,
                        "end": len(fallback_audio) / SAMPLE_RATE,
                        "overlap": False,
                        "separation_applied": False,
                        "audio": fallback_audio,
                    }]

                valid_turns: List[SpeakerTurnTask] = []
                for turn in turns:
                    turn_audio = turn.get("audio")
                    if turn_audio is None or len(turn_audio) == 0:
                        continue
                    valid_turns.append(
                        SpeakerTurnTask(
                            audio=np.asarray(turn_audio, dtype=np.float32),
                            start_ts=mixed_task.start_ts + float(turn.get("start", 0.0)),
                            end_ts=mixed_task.start_ts + float(turn.get("end", 0.0)),
                            segment_id=mixed_task.segment_id,
                            order_index=len(valid_turns),
                            total_turns=0,
                            local_label=str(turn.get("speaker", "SPEAKER_00")),
                            overlap=bool(turn.get("overlap", False)),
                            separation_applied=bool(turn.get("separation_applied", False)),
                            verified_identity=turn.get("verified_identity"),
                            refined_voice=bool(turn.get("refined_voice")),
                        )
                    )

                total_turns = len(valid_turns)
                if total_turns == 0:
                    continue

                if total_turns == 1 and not valid_turns[0].overlap and not valid_turns[0].separation_applied:
                    valid_turns[0].preview = mixed_task.preview
                grouped_stems = {}
                for turn_task in valid_turns:
                    try:
                        if turn_task.separation_applied and os.getenv("COMBOT_TRACK_ID", "1") == "1":
                            result = turn_task.verified_identity or speaker_tracker.separated_identity(turn_task.audio)
                            group = (turn_task.start_ts, turn_task.end_ts, result[0])
                            grouped_stems.setdefault(group, []).append(turn_task)
                        elif not turn_task.overlap or turn_task.separation_applied:
                            voice_context.whole_solo=(total_turns==1 and not turn_task.overlap and
                                                      not turn_task.separation_applied)
                            try:
                                result = speaker_tracker.identify_turn(turn_task.audio, turn_task.start_ts, turn_task.end_ts)
                            finally:
                                voice_context.whole_solo=False
                        else:
                            continue
                        turn_task.speaker_id, turn_task.role_name, turn_task.confidence = result
                    except Exception as exc:
                        print(f"[{client_id}] voiceprint skipped: {exc}")
                for (_, _, sid), stems in grouped_stems.items():
                    if sid != "unknown" and len(stems) > 1:
                        for stem in stems:
                            stem.speaker_id, stem.role_name, stem.confidence = "unknown", "待确认", 0.

                speakers_by_span = {}
                for stem in valid_turns:
                    if stem.separation_applied and stem.speaker_id != "unknown":
                        span = (stem.start_ts, stem.end_ts)
                        speakers_by_span.setdefault(span, set()).add(stem.speaker_id)

                for idx, turn_task in enumerate(valid_turns):
                    span = (turn_task.start_ts, turn_task.end_ts)
                    turn_task.shared_reply = (turn_task.separation_applied and turn_task.speaker_id != "unknown"
                                              and len(speakers_by_span.get(span, ())) > 1)
                    turn_task.order_index = idx
                    turn_task.total_turns = total_turns
                    put_queue_drop_oldest(speaker_turn_queue, turn_task, "单说话人片段")
                print(f"[{client_id}] perception_ms={1000*(time.monotonic()-perception_started):.1f} turns={total_turns}")
        except Exception as e:
            print(f"❌ [{client_id}] 分人线程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            diarize_done.set()
            print(f"🧩 [{client_id}] 分人线程结束")

    def infer_loop(thread_id=0):
        """Thread B: 推理线程 - Whisper + LLM + TTS（支持多线程）"""
        # 优化：添加最近处理文本缓存，避免重复处理
        last_processed_text = None
        last_processed_time = 0
        previous_voice_turn = None
        MIN_REPEAT_INTERVAL = 2.0  # 最小重复间隔：2秒内不处理相同文本

        try:
            print(f"🤖 [{client_id}] 推理线程#{thread_id}启动")
            with closing(_recognized_turns(speaker_turn_queue, diarize_done)) as recognized:
                for task, user_text in recognized:
                    speaker_id, role_name, speaker_confidence = task.speaker_id, task.role_name, task.confidence
                    prev = previous_voice_turn
                    voice_context.adjacent = bool(
                        prev and prev[0] == speaker_id and prev[2] == client_id
                        and 0 <= task.start_ts-prev[1] <= 1.4 and not task.overlap and task.total_turns==1)
                    previous_voice_turn = ((speaker_id,task.end_ts,client_id) if user_text and
                                           not getattr(task,"clarify_polarity",False) and not getattr(task,"clarification",None) and
                                           speaker_id!="unknown" and not task.overlap and task.total_turns==1 else None)

                    if not user_text:
                        continue

                    current_time = time.time()
                    dedupe_key = f"{task.segment_id}|{task.order_index}|{role_name}|{user_text}"
                    is_duplicate = (dedupe_key == last_processed_text and
                                    (current_time - last_processed_time) < MIN_REPEAT_INTERVAL)
                    if is_duplicate:
                        print(f"⚠️ [{client_id}] 检测到重复 turn，跳过: {user_text[:30]}...")
                        continue

                    print(
                        f"📝 [{client_id}] turn识别: [{role_name}] {user_text[:50]}... "
                        f"(speaker={speaker_id}, conf={speaker_confidence:.3f}, "
                        f"order={task.order_index}/{task.total_turns}, "
                        f"overlap={task.overlap}, separation={task.separation_applied})"
                    )

                    if user_text.lower() in EXIT_COMMANDS:
                        print(f"👋 [{client_id}] 客户端请求退出")
                        running.clear()
                        conn.shutdown(socket.SHUT_RD)
                        break

                    if user_text:
                        try:
                            voice_context.clarify_polarity=getattr(task,"clarify_polarity",False)
                            voice_context.clarification=getattr(task,"clarification",None)
                            args = (user_text, client_id, conn, speaker_id, role_name, speaker_confidence)
                            if task.shared_reply:
                                process_conversation_streaming(*args, shared_reply=True)
                            else:
                                process_conversation_streaming(*args)
                        except Exception as exc:
                            print(f"[{client_id}] reply failed: {exc}")
                            send_text_to_tts_service("这次没能回答，请再说一次。", conn, client_id)
                        finally:
                            voice_context.clarify_polarity=False
                            voice_context.clarification=None
                    last_processed_text = dedupe_key
                    last_processed_time = time.time()

        except Exception as e:
            print(f"❌ [{client_id}] 推理线程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print(f"🤖 [{client_id}] 推理线程结束")

    # 混合音频按人分段后，为了保持时序，先固定为单推理线程
    NUM_INFER_THREADS = 1

    # 启动接收线程
    recv_thread = threading.Thread(target=recv_loop, name=f"Recv-{client_id}", daemon=True)
    recv_thread.start()

    # 启动分人线程
    diarize_thread = threading.Thread(target=diarize_loop, name=f"Diarize-{client_id}", daemon=True)
    diarize_thread.start()

    # 启动多个推理线程
    infer_threads = []
    for i in range(NUM_INFER_THREADS):
        infer_thread = threading.Thread(
            target=infer_loop,
            args=(i,),
            name=f"Infer-{client_id}-{i}",
            daemon=True
        )
        infer_thread.start()
        infer_threads.append(infer_thread)

    try:
        # 等待接收线程结束
        recv_thread.join()
        # 等待分人线程处理完混合段
        diarize_thread.join()
        # 等待推理线程处理完队列中的剩余任务
        for infer_thread in infer_threads:
            infer_thread.join()
    except Exception as e:
        print(f"❌ [{client_id}] 线程等待出错: {e}")
    finally:
        with _output_lock:
            output = _outputs.pop(conn, None)
        if output:
            output.close()
        conn.close()
        print(f"❌ [{client_id}] 客户端断开")


def main():
    """主函数"""
    # 加载模型
    try:
        load_models()
    except Exception as e:
        raise SystemExit(f"模型加载失败: {e}") from e

    # 启动服务器
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((HOST, PORT))
        server.listen(5)  # 允许最多5个待处理连接
        print(f"🚀 AudioServer 启动 {HOST}:{PORT}")
        print("等待客户端连接...")
        print("=" * 60)

        while True:
            conn, addr = server.accept()
            # 为每个客户端创建新线程
            client_thread = threading.Thread(
                target=handle_client,
                args=(conn, addr),
                daemon=True
            )
            client_thread.start()
    except KeyboardInterrupt:
        print("\n🛑 服务器正在关闭...")
    except Exception as e:
        print(f"❌ 服务器错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        server.close()
        print("✅ 服务器已关闭")


if __name__ == "__main__":
    main()
