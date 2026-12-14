import json
import os
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def patch_torchaudio_for_speechbrain():
    """
    兼容新版 torchaudio 与 SpeechBrain 的旧 backend API 依赖。
    在 torchaudio 2.9+ 中，这些接口可能已不存在。
    """
    import torchaudio

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]

    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"

    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda backend: None


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """对向量做 L2 归一化。"""
    vector = np.asarray(vector, dtype=np.float32)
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


class SpeakerEmbedder:
    """基于 SpeechBrain ECAPA-TDNN 的声纹嵌入器。"""

    def __init__(
        self,
        model_source: str,
        cache_dir: str,
        device: Optional[str] = None,
        target_sample_rate: int = 16000,
        min_duration_sec: float = 0.8,
    ):
        self.model_source = model_source
        self.cache_dir = cache_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.target_sample_rate = target_sample_rate
        self.min_duration_sec = min_duration_sec
        self._classifier = None
        self._lock = threading.Lock()

    def _load_classifier(self):
        if self._classifier is not None:
            return self._classifier
        with self._lock:
            if self._classifier is not None:
                return self._classifier
            patch_torchaudio_for_speechbrain()
            try:
                from speechbrain.utils.fetching import LocalStrategy
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 speechbrain，无法使用 ECAPA 声纹模型。请先安装 speechbrain。"
                ) from exc

            os.makedirs(self.cache_dir, exist_ok=True)
            self._classifier = EncoderClassifier.from_hparams(
                source=self.model_source,
                overrides={"pretrained_path": self.model_source},
                savedir=self.cache_dir,
                run_opts={"device": self.device},
                local_strategy=LocalStrategy.NO_LINK,
            )
        return self._classifier

    def _resample_if_needed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate == self.target_sample_rate:
            return audio.astype(np.float32, copy=False)
        if len(audio) == 0:
            return np.zeros(0, dtype=np.float32)
        old_indices = np.arange(len(audio), dtype=np.float32)
        target_length = int(len(audio) * self.target_sample_rate / sample_rate)
        if target_length <= 0:
            return np.zeros(0, dtype=np.float32)
        new_indices = np.linspace(0, len(audio) - 1, target_length, dtype=np.float32)
        return np.interp(new_indices, old_indices, audio).astype(np.float32, copy=False)

    def encode(self, audio: np.ndarray, sample_rate: int) -> Optional[np.ndarray]:
        if audio is None:
            return None
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        audio = self._resample_if_needed(audio, sample_rate)
        min_samples = int(self.target_sample_rate * self.min_duration_sec)
        if len(audio) < min_samples:
            return None
        peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
        if peak < 1e-4:
            return None

        classifier = self._load_classifier()
        wav = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = classifier.encode_batch(wav)
        embedding = embedding.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
        if embedding.size == 0:
            return None
        return normalize_vector(embedding)


_short_voice_model = None
_short_voice_lock = threading.Lock()


def session_voice_embedding(audio):
    """Use the local diarization bundle's independent WeSpeaker model on in-memory PCM."""
    global _short_voice_model
    if len(audio) < 16000*.45 or _short_voice_model is False:
        return None
    with _short_voice_lock:
        if _short_voice_model is None:
            try:
                from pathlib import Path
                from diarize_service import resolve_pyannote_pipeline_path
                patch_torchaudio_for_speechbrain()
                from pyannote.audio import Model
                path = Path(resolve_pyannote_pipeline_path())
                folder = path.parent if path.is_file() else path
                _short_voice_model = Model.from_pretrained(str(folder/'embedding'/'pytorch_model.bin')).eval()
            except Exception as exc:
                print(f"[identity] session voice model unavailable: {exc}")
                _short_voice_model = False
        if _short_voice_model is False:
            return None
        peak = float(np.max(np.abs(audio)))
        if peak <= 1e-6:
            return None
        x = torch.from_numpy(np.array(audio*(.85/peak), dtype=np.float32))[None,None]
        try:
            with torch.inference_mode():
                vec = _short_voice_model(x).detach().cpu().numpy().reshape(-1)
        except (ValueError, RuntimeError) as exc:
            print(f"[identity] session voice evidence unavailable: {exc}")
            return None
        return normalize_vector(vec) if np.isfinite(vec).all() else None


def short_voice_template(recordings, embedder):
    """Mean cosine reference for short, telephone-band separated speech."""
    from scipy.signal import resample_poly

    window = 14000  # 875 ms at 16 kHz
    references = []
    for audio in recordings:
        if len(audio) < window:
            continue
        narrow = resample_poly(resample_poly(audio, 1, 2), 2, 1)[:len(audio)]
        views = []
        for start in np.unique(np.linspace(0, len(audio) - window, 5, dtype=int)):
            part = narrow[start:start + window]
            peak = float(np.max(np.abs(part)))
            if peak < 1e-4:
                continue
            vector = embedder.encode(np.tile(part / peak * .8, 2), 16000)
            if vector is not None:
                views.append(normalize_vector(vector))
        if len(views) >= 3:
            references.append(np.mean(views, axis=0))
    # Keep the norm: the dot product is the mean of window cosines.
    if len(references) >= 2:
        return np.mean(references, axis=0)
    return None


class SpeakerRegistry:
    """已注册角色模板库。"""

    def __init__(
        self,
        registry_path: str,
        high_confidence_threshold: float = 0.78,
        medium_confidence_threshold: float = 0.68,
    ):
        self.registry_path = registry_path
        self.high_confidence_threshold = high_confidence_threshold
        self.medium_confidence_threshold = medium_confidence_threshold
        self._lock = threading.Lock()
        self._payload = self._default_payload()
        self.load()

    def _default_payload(self) -> Dict:
        return {
            "updated_at": time.time(),
            "thresholds": {
                "high_confidence": self.high_confidence_threshold,
                "medium_confidence": self.medium_confidence_threshold,
            },
            "speakers": [],
        }

    def load(self):
        need_init_file = False
        with self._lock:
            if not os.path.isfile(self.registry_path):
                os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
                self._payload = self._default_payload()
                need_init_file = True
            else:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    self._payload = json.load(f)
                thresholds = self._payload.get("thresholds", {})
                self.high_confidence_threshold = float(
                    thresholds.get("high_confidence", self.high_confidence_threshold)
                )
                self.medium_confidence_threshold = float(
                    thresholds.get("medium_confidence", self.medium_confidence_threshold)
                )
        if need_init_file:
            self.save()

    def save(self):
        with self._lock:
            os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
            self._payload["updated_at"] = time.time()
            self._payload["thresholds"] = {
                "high_confidence": self.high_confidence_threshold,
                "medium_confidence": self.medium_confidence_threshold,
            }
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump(self._payload, f, ensure_ascii=False, indent=2)

    def get_speakers(self) -> List[Dict]:
        return list(self._payload.get("speakers", []))

    def has_registered_speakers(self) -> bool:
        return len(self._payload.get("speakers", [])) > 0

    def get_role_map(self) -> Dict[str, str]:
        return {
            str(item.get("speaker_id")): str(item.get("role_name", "未知用户"))
            for item in self._payload.get("speakers", [])
            if item.get("speaker_id")
        }

    def match_embedding(self, embedding: np.ndarray) -> Tuple[Optional[Dict], float]:
        best_item = None
        best_score = -1.0
        for item in self._payload.get("speakers", []):
            centroid = np.asarray(item.get("embedding", []), dtype=np.float32)
            centroid = normalize_vector(centroid)
            if centroid.size == 0:
                continue
            score = cosine_similarity(embedding, centroid)
            if score > best_score:
                best_score = score
                best_item = item
        return best_item, float(best_score)

    def register_audio(self, role_name, recordings, embedder, speaker_id=None):
        """Register matching ECAPA and WeSpeaker centroids from the same 16 kHz mono clips."""
        primary, secondary, clips = [], [], []
        for recording in recordings:
            audio = np.asarray(recording, dtype=np.float32)
            if audio.ndim != 1 or not np.isfinite(audio).all():
                raise ValueError("Expected finite mono PCM at 16 kHz")
            ecapa = embedder.encode(audio, 16000)
            if ecapa is not None:
                primary.append(ecapa)
                clips.append(audio)
                secondary.append(session_voice_embedding(audio))
        independent = None
        if secondary and all(v is not None for v in secondary):
            independent = normalize_vector(np.mean(secondary, axis=0))
        return self.register_embeddings(role_name, primary, speaker_id, independent, short_voice_template(clips, embedder))

    def register_embeddings(
        self,
        role_name: str,
        embeddings: List[np.ndarray],
        speaker_id: Optional[str] = None,
        wespeaker_embedding: Optional[np.ndarray] = None,
        short_reference: Optional[np.ndarray] = None,
    ) -> Dict:
        valid_embeddings = [normalize_vector(e) for e in embeddings if e is not None and np.asarray(e).size > 0]
        if not valid_embeddings:
            raise ValueError("没有可用于注册的有效声纹向量。")
        centroid = normalize_vector(np.mean(np.stack(valid_embeddings, axis=0), axis=0))
        speaker_id = speaker_id or f"reg_{uuid.uuid4().hex[:8]}"
        entry = {
            "speaker_id": speaker_id,
            "role_name": role_name,
            "embedding": centroid.tolist(),
            "sample_count": len(valid_embeddings),
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        if short_reference is not None:
            ref = np.asarray(short_reference, dtype=np.float32)
            if ref.shape != centroid.shape or not np.isfinite(ref).all() or not 0 < np.linalg.norm(ref) <= 1.00001:
                raise ValueError("Invalid short voice reference")
            entry["short_reference"] = ref.tolist()
        if wespeaker_embedding is not None:
            vec = np.asarray(wespeaker_embedding, dtype=np.float32)
            if vec.shape != (256,) or not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-8:
                raise ValueError("Invalid WeSpeaker registration vector")
            entry["wespeaker_embedding"] = normalize_vector(vec).tolist()
        with self._lock:
            speakers = self._payload.setdefault("speakers", [])
            for idx, item in enumerate(speakers):
                if item.get("speaker_id") == speaker_id:
                    speakers[idx] = entry
                    break
            else:
                speakers.append(entry)
        self.save()
        return entry
