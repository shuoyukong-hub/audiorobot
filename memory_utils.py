import json
import os

MEMORY_PATH = "./memory.json"

MAX_RECENT_ROUNDS = 6
MAX_RECENT_MESSAGES = MAX_RECENT_ROUNDS * 2

def load_memory():
    if not os.path.exists(MEMORY_PATH):
        return {
            "summary": "",
            "facts": [],
            "recent_messages": []
        }
    with open(MEMORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_memory(memory):
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)

def append_message(memory, role, content):
    memory["recent_messages"].append({
        "role": role,
        "content": content
    })
    memory["recent_messages"] = memory["recent_messages"][-MAX_RECENT_MESSAGES:]
