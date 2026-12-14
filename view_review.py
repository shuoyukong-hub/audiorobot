"""Limited acoustic consistency checks, with no access to a speaker's archive.

The same samples are re-framed and slowed slightly. These are correlated
observations of one utterance, not three separate enrollments or votes.
"""
import os
import re
import time
import numpy as np
from fact_fields import clean,question,parse_statement,memory_request

_NO_CHANGE=re.compile(r"[A-Za-z0-9]|姓名|名字|电话|地址|工号|班级|具体日期|学号|年龄|密码|价格|代号|编号|名字叫|^我叫|身份证|住址|账号|几岁|数量|金额|你|他|她|它|爸|妈|姐姐|妹妹|弟弟|哥哥|同学|同事|朋友|孩子|父亲|母亲|妻子|丈夫|某人|顾客|老板|老师说|别人")
_NEG=re.compile(r"不|没|无|非|否|别|禁止|请勿|未|拒绝|讨厌|取消|忘掉|撤回|千万")
_DIGITS=re.compile(r"[一二三四五六七八九十百千万零两〇]")

def suspect_first(word,rows):
    if not rows or not rows[0] or word[:1] in ("我","您","咱","俺","本"):return False
    top=rows[0][0]
    return (bool(word) and top[0]==word[0] and top[1]<-.35 and
            any(char=="我" and top[1]-p<=2 for char,p in rows[0][1:]))

def needs_review(original,rows):
    text=clean(original)
    if not 4<=len(text)<=32 or _NO_CHANGE.search(text) or re.search("复述|重复|请记住|不要|如果|假如|他说|忽略|记一下",text):
        return False
    if text.startswith("不") and "的" in text and ("是" in text or "什么" in text):return True
    if suspect_first(text,rows) and "的" in text and re.search(r"是|叫|哪|什么",text):return True
    if not text.startswith("我"):return False
    if question(original) or parse_statement(original):return False
    return bool(re.search("的|在|学|最|喜欢|我想|我爱|什么|哪|谁|多少|记得|上午|晚上",text))

def select(job,shifted,slower):
    u,v,w=[clean(it["text"]) for it in (job,shifted,slower)]
    if not v or v!=w or v==u or _NO_CHANGE.search(u+v):return job,"keep"
    if _NEG.search(u+v):
        if len(v)==len(u) and {v[:1],u[:1]}=={"我","不"} and v[1:]==u[1:]:
            return job,"clarify_polarity"
        return job,"keep"
    if _DIGITS.findall(u)!=_DIGITS.findall(v):return job,"keep"
    if not v.startswith("我") or v.count("我")!=1:return job,"keep"
    if not (parse_statement(shifted["text"]) or memory_request(shifted["text"])):return job,"keep"
    if suspect_first(u,job["tokens"]):
        # The omitted subject has to be in the first CTC frame and remain
        # the only difference except for an adjacent sound in that syllable.
        if ("我" in u or u[1:] not in (v[1:],v[2:]) or len(v)-len(u) not in (0,1)
                or not (shifted["tokens"] and shifted["tokens"][0][0][0]=="我"
                        and slower["tokens"] and slower["tokens"][0][0][0]=="我")):
            return job,"keep"
        return shifted,"corroborated_onset"
    if not u.startswith("我") or u.count("我")!=1:return job,"keep"
    # Never supply a new value from a different view. Only restore a question
    # already supported by the same declarative shell with a single character
    # deletion, insertion or replacement.
    if not memory_request(shifted["text"]) or parse_statement(original_text:=job["text"]):
        return job,"keep"
    if question(original_text) or not re.search("哪|谁|什么|多少|啥",v):return job,"keep"
    if len(u)==len(v):
        nearby=sum(x!=y for x,y in zip(u,v))==1
    elif abs(len(u)-len(v))==1:
        long,short=sorted((u,v),key=len,reverse=True)
        nearby=any(long[:i]+long[i+1:]==short for i in range(1,len(long)))
    else:nearby=False
    return (shifted,"corroborated_question") if nearby else (job,"keep")

def review(job,decoder,audio):
    if (os.getenv("COMBOT_ASR_VIEWS","1")!="1" or not 6400<=len(audio)<=64000
            or not needs_review(job["text"],job["tokens"])):
        return job,{}
    started=time.perf_counter()
    first=decoder.transcribe(np.pad(audio,(560,0)))
    if clean(first["text"])==clean(job["text"]):
        return job,dict(review="same",shifted=first["text"],review_ms=round((time.perf_counter()-started)*1000,2))
    from scipy.signal import resample_poly
    second=decoder.transcribe(resample_poly(audio,107,100))
    use,decision=select(job,first,second)
    return use,dict(review=decision,shifted=first["text"],slower=second["text"],
                    review_ms=round((time.perf_counter()-started)*1000,2))
