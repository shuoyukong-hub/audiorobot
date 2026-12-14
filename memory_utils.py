import json
import os
import re
import hashlib
import tempfile
from pathlib import Path

MEMORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")

MAX_RECENT_ROUNDS = 12
MAX_RECENT_MESSAGES = MAX_RECENT_ROUNDS * 2

LEGACY_ROLE_LETTER_PATTERN = re.compile(r"^用户([A-Z])$")
LEGACY_ROLE_NUMBER_PATTERN = re.compile(r"^用户(\d+)$")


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


def _normalize_role_name(role_name):
    if not role_name:
        return role_name
    if str(role_name).startswith("角色"):
        return role_name
    match = LEGACY_ROLE_LETTER_PATTERN.match(str(role_name))
    if match:
        index = ord(match.group(1)) - ord("A") + 1
        if index > 0:
            return f"角色{_to_chinese_number(index)}"
    match = LEGACY_ROLE_NUMBER_PATTERN.match(str(role_name))
    if match:
        return f"角色{_to_chinese_number(int(match.group(1)))}"
    return role_name


def _normalize_message(message):
    """统一消息结构，确保 memory.json 中始终带有角色标注字段。"""
    role = message.get("role", "user")
    speaker_role = _normalize_role_name(message.get("speaker_role"))
    default_display_role = "助手" if role == "assistant" else (speaker_role if speaker_role else "用户")
    display_role = _normalize_role_name(message.get("display_role"))
    if role == "user" and speaker_role and (display_role is None or display_role == "用户"):
        display_role = speaker_role
    elif display_role is None:
        display_role = default_display_role
    normalized = {
        "role": role,
        "content": message.get("content", ""),
        "display_role": display_role,
    }

    if "speaker_id" in message and message["speaker_id"] is not None:
        normalized["speaker_id"] = message["speaker_id"]
    if "speaker_role" in message and message["speaker_role"] is not None:
        normalized["speaker_role"] = message["speaker_role"]
    if "speaker_confidence" in message and message["speaker_confidence"] is not None:
        normalized["speaker_confidence"] = float(message["speaker_confidence"])

    for key, value in message.items():
        if key not in normalized:
            normalized[key] = value
    return normalized


def _normalize_memory(memory):
    """兼容旧 memory.json，并补齐新的角色标注结构。"""
    normalized = {
        "turn_count": int(memory.get("turn_count", 0)),
        "summary": memory.get("summary", ""),
        "facts": memory.get("facts", []),
        "recent_messages": [],
        "speaker_map": {
            speaker_id: _normalize_role_name(role_name)
            for speaker_id, role_name in (memory.get("speaker_map", {}) or {}).items()
        },
        "speaker_facts": memory.get("speaker_facts", {}),
    }
    if "owner_v2" in memory:
        normalized["owner_v2"] = memory["owner_v2"]
    if "turn_archive" in memory:
        normalized["turn_archive"] = memory["turn_archive"]
    recent_messages = memory.get("recent_messages", [])
    normalized["recent_messages"] = [_normalize_message(msg) for msg in recent_messages][-MAX_RECENT_MESSAGES:]
    for msg in normalized["recent_messages"]:
        speaker_id = msg.get("speaker_id")
        speaker_role = msg.get("speaker_role")
        if speaker_id and speaker_role and speaker_id not in normalized["speaker_map"]:
            normalized["speaker_map"][speaker_id] = speaker_role
        if speaker_id:
            normalized["speaker_facts"].setdefault(speaker_id, [])
    return normalized

def speaker_memory_path(client_host, speaker_id):
    key = json.dumps([client_host, speaker_id], ensure_ascii=True).encode()
    return Path(os.getenv("COMBOT_DATA_DIR", Path(__file__).parent / "data")) / "memories" / (hashlib.sha256(key).hexdigest() + ".json")


def load_memory(path=MEMORY_PATH):
    if not os.path.exists(path):
        return _normalize_memory({
            "summary": "",
            "facts": [],
            "recent_messages": [],
            "speaker_map": {},
            "speaker_facts": {}
        })
    with open(path, "r", encoding="utf-8") as f:
        return _normalize_memory(json.load(f))

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = f.name
        try:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            os.unlink(temp)
            raise
    try:
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def save_memory(memory, path=MEMORY_PATH):
    atomic_json(path, _normalize_memory(memory))


def append_message(memory, role, content, **extra_fields):
    message = {
        "role": role,
        "content": content,
        "display_role": "助手" if role == "assistant" else "用户",
    }
    message.update(extra_fields)
    memory.setdefault("recent_messages", []).append(_normalize_message(message))
    memory["recent_messages"] = memory["recent_messages"][-MAX_RECENT_MESSAGES:]
