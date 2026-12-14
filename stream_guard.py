"""Stop a degenerate streaming generation before it fills a speech queue.

Per-reply, no global state, no embeddings, transcript labels or script facts.
A normal repetition such as a pair of short affirmative words is permitted.
"""
import re
import threading
import unicodedata

PREFIX=re.compile(r"^\s*(?:(?:用户|角色|说话人|参会者|发言人)\s*(?:[A-Za-z]|\d+|[一二三四五六七八九十]+)|spk_\d+|助手|机器人)\s*[:：]\s*",re.I)

def letters(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s) if c.isalnum()).lower()

class StopOnEvent:
    def __init__(self,event):
        self.event=event
    def __call__(self,input_ids,scores,**kwargs):
        return self.event.is_set()

class LiveGuard:
    def __init__(self):
        self.stop=threading.Event()
        self.stopping=StopOnEvent(self.stop)
        self.keys=[]
        self.accepted=[]
        self.reason=""
        self.suppressed_labels=0
        self.changed=False

    def cancel(self,reason):
        if not self.stop.is_set():
            self.reason=reason
            self.changed=True
            self.stop.set()

    def consider(self,phrase):
        if self.stop.is_set():return ""
        raw=phrase.strip()
        if not raw:return ""
        clean=PREFIX.sub("",raw)
        if clean!=raw:
            self.suppressed_labels+=1
            self.changed=True
            if self.suppressed_labels>=3:
                self.cancel("role_loop")
                return ""
        key=letters(clean)
        if not key:
            # A bare protocol label or punctuation does not contain speech.
            self.changed=True
            return ""
        allkeys=self.keys+[key]
        for k in range(1,min(6,len(allkeys)//2)+1):
            segment=allkeys[-k:]
            if segment!=allkeys[-2*k:-k]:continue
            if sum(map(len,segment))>=5 or (len(allkeys)>=3*k and segment==allkeys[-3*k:-2*k]):
                self.cancel("repeated_clause" if k==1 else "repeated_cycle")
                return ""
        # Stop obvious unpunctuated generation loops too. Do not treat repeated
        # digits or short onomatopoeia as evidence to silently edit their value.
        if len(key)>=15 and not key.isdigit():
            for n in range(5,min(32,len(key)//3)+1):
                if key.endswith(key[-n:]*3):
                    self.cancel("internal_repetition")
                    return ""
        return clean

    def mark_accepted(self,phrase):
        self.accepted.append(phrase)
        self.keys.append(letters(phrase))

    def text(self):
        return "".join(self.accepted)
