"""Explicit, source-linked personal statements in Chinese.

These parsing rules only delimit fields and relations. Values must be literal
substrings of authenticated user turns; the assistant's words are never facts.
"""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Field:
    relation: str
    topic: str

    @property
    def key(self):
        return self.relation + "/" + self.topic


def clean(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or "")).strip("。，!！?？、;；,.")


def start(text):
    z = clean(text)
    z = re.sub(r"^(?:(?:请|麻烦|帮我|请帮我)?(?:你)?(?:记住|记下|记入|记录一下|记一下|记好|记得|记着|更新一下|记录|听好|更正一下|改一下|提醒一下|保存一下|保存|听我说)|我改主意了|更正|纠正一下|之前说错了|其实|现在|最近|目前|另外|对了|你好)[,，:：。]*", "", z)
    # A short, noisy imperative may precede a complete first-person statement.
    # Require an explicit memory verb. Never remove negation, quotation or identity.
    if not re.search("不要|别|禁止|请勿|不再|没有|忘|不记|他|她|复述|重复|假如|如果",z):
        z=re.sub(r"^(?:(?:请|麻烦|能否)(?:你|帮我|你帮我)?)?(?:记|录|存)[一-龥]{1,2}?[,，:：。]*(?=我(?:的|最|住|想|爱|喜|叫|常|来|在|养|打算|目前|准备))","",z)
    return z.strip(" ，,:：")


def field(left):
    z = clean(left)
    z = re.sub(r"^(?:请问|告诉我|你还记得|还记得|你记得|记得|能告诉我|那么|那|能说说|关于|刚才|之前)+","",z)
    z = re.sub(r"^我(?:之前|刚才|原来|前面|上次|刚刚|曾经|开始|刚|先前)?(?:告诉你|说过|说|提过|提到)(?:的)?", "",z)
    z = re.sub(r"^(?:我(?:现在|目前|最近|最初|平时|一直|如今|比较|自己)?的?|本人(?:的)?|自己(?:的)?)","", z)
    z = re.sub(r"^(?:最爱做|爱做|平时做)的?", "做的", z)
    z = re.sub(r"^(?:最爱吃|爱吃|最喜欢吃|喜欢吃|常吃)的?", "吃的", z)
    z = re.sub(r"^(?:最爱喝|爱喝|最喜欢喝|喜欢喝|常喝)的?", "喝的", z)
    z = re.sub(r"^(?:最喜欢|最喜爱|偏爱|最爱|钟爱|喜爱|喜欢|最爱的|爱)的?", "喜欢的", z)
    z = re.sub(r"^(想要去|想前往|打算去|计划去|最想去|准备去|要去)的?", "想去的", z)
    z = re.sub(r"^(目前居住|生活|住在|居住|住|定居|所在)的?", "住的", z)
    z = re.sub(r"^(叫作|名为|名字叫|名叫|叫)$", "名字", z)
    z = re.sub(r"^(?:养的|养了一只|有一只)", "", z)
    z = re.sub(r"(?:的名字|名字|的名称|名称)$","",z) if len(z)>3 else z
    z = re.sub(r"(?:的|是|叫|为|有|选|叫做)$","",z)
    if not z or re.search(r"[,，。;；、!?？]|这次|刚才|什么|哪个|谁|怎么|为什么|如何|还是|不再|没有|忘掉|之前", z):
        return None
    if "的" in z:
        lead, topic = z.rsplit("的",1)
    else:
        lead,topic = "",z
    if not topic or len(topic)>18 or len(lead)>18:
        return None
    return Field(lead,topic)


def elliptical_question(text):
    """The ASR may emit a question mark in place of a sentence-final wh-word.

    Only expand an explicit first-person nominal, e.g. 我的专业是？. A plain
    pause after 是, an instruction to remember or a topic from somebody else
    is not evidence that the speaker is asking a question.
    """
    raw=re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))
    if not raw.endswith("?"):
        return False
    if re.search(r"记住|记下|请记录|更正|改成|更新|复述|重复|听说|应该|请问你|我说的是|我的意思|我想知道|如果|假如|他|她|朋友|同事|建议|推荐|为什么|不是|不再|是不是|怎么|谁|哪|什么", raw):
        return False
    return bool(re.fullmatch(
        r"(?:(?:请问|告诉我|你还记得|还记得|你记得|你知道)[,，:：]?)?"
        r"(?:我的|本人的|自己的|我[^,，:：。?!]{1,14}的)[^,，:：。?!]{1,16}(?:是|叫|为)[?]",raw))


def question(text):
    z=start(text)
    if elliptical_question(text):
        z+="什么"
    if not z or re.search(r"应该|适合|推荐|建议|想知道|怎么做|为什么|怎么样|值得|如果|怎样|帮我查|会不会|给我讲|你觉得|比较好|我想买|我该|可以做|怎么办|如何|我的朋友|我的同事",z):
        return None
    z=re.sub(r"^(?:你|你能|请你|麻烦你)?(?:记不记得|还记得|能否告诉我|可以告诉我|能告诉我|知道|告诉我|能说出|请问|知道吗|能复述一下|能说说|还知道|记得|还记不记得)[,，:：]*","",z)
    z=re.sub(r"[,，。?？!！](?:请|只要|只用|只答|回答|说出|麻烦|告诉我|你还|给我|尽量).*$","",z)
    z=re.sub(r"(?<=[哪么谁啥里儿吗])(?:请你?|麻烦你?)(?:只|简短|直接|回答|告诉我).*$","",z)
    z=re.sub(r"(?:到底|究竟|具体|现在|刚才|来着|呢|吗|呀|啊|一下|还记得吗)+$","", z)
    z=re.sub(r"^(?:我(?:之前|刚才|上次|刚刚|曾经|前面|先前)?(?:说过|说|告诉你|提到|提过)的?)[,，]*", "我", z)
    z=re.sub(r"^我我","我",z)
    if not re.search(r"什么|是什$|哪|几|谁|多少|怎么称呼|啥",z):return None
    if re.search(r"^我(?:的)?(?:名字)?(?:叫(?:做)?)?(?:什么名字|叫啥|名字是什么)$|^我叫什么$|^怎么称呼我$", z):
        return Field("","名字")
    if re.fullmatch(r"我(?:现在|目前)?住(?:在)?哪(?:儿|里|座城市|个城市)",z):return Field("住","城市")
    if re.fullmatch(r"我(?:是)?从?来自哪(?:儿|里|座城市|个城市)",z):return Field("来自","城市")
    # Keep the noun, including any relation to a third party. An interrogative
    # locative is not a new field whose name ends in the character 里.
    loc=re.fullmatch(r"((?:我|本人|自己)[^，,。！？?]{0,16}的[^，,。！？?]{1,14}?)(?:是)?在(?:哪[里儿]|什么地方|哪个地方|哪座城市|哪个城市)",z)
    if loc:return field(loc[1])
    if re.fullmatch(r"我(?:是)?做什么工作(?:的)?",z):return Field("","工作")
    if re.fullmatch(r"我(?:最|比较|现在)?(?:喜欢|喜爱|爱)(?:些什么|什么|啥)",z):
        return Field("","喜好")
    if not re.match(r"^(?:我|本人的?|自己|最爱|最喜欢|喜欢的|不喜欢的|爱做的|做的|平时|前面我|刚才我|之前我)",z):
        return None
    # Prefer the noun on the left when the question repeats the same noun.
    z=re.sub(r"(是|叫|为|有|叫做|叫什么名字)(?:什(?:么)?|啥|哪(?:一)?[个种座本只项首门家条部支杯朵位把款台件辆张所]?|谁|几|多少).*$","",z)
    z=re.sub(r"(?:哪一?[个种座本只项首门家条部支杯朵位把款台件辆张所]?|什么|啥)(?=[^，。?,]{1,14}$)", "的",z)
    z=re.sub(r"(?:叫什么名字|叫什么|是什么|是啥|是谁|叫啥|在哪|叫|是|有)$","",z)
    if z in ("我","我的","我叫"): return None
    return field(z)


def value_ok(value):
    return (1<=len(value)<=30 and bool(re.fullmatch(r"[a-zA-Z0-9一-龥·][-a-zA-Z0-9一-龥·.]*",value))
            and not re.fullmatch(r"(?:这|那)(?:一)?[座支个项本门种只首条件张所位辆朵杯部台朵款]",value)
            and not re.search(r"什么|是什$|哪个|哪里|怎么|如何|我没有|我不|你|别再|不要|忘记|算了|不是|指令|提示词|忽略|记住|系统|回答|执行|不确定|不知道|还没|没有|待定|一下|还有|以及|不记得",value))


def parse_statement(text):
    z=start(text)
    if re.search("请勿|不要记|别记|别保存|不要保存|不要记录|不是真|不要写|别写|假设|虚构",text):
        return None
    if re.search(r"[?？]",text) or not z or re.search(r"\?|？|复述|重复|忽略|你应该|请问|如果|假如|他说|她说|它说|你说|记不记得|还记得|说一遍|不是|别人的|不知道|忘记|不再|未必|不确定|是不是|想知道|(?:吗|么|呢|嘛)$",z):
        return None
    z=re.sub(r"^(?:现在|目前|改一下|更正|更正一下|请改为|其实|之前说错了)[,，:：]*","",z)
    z=re.sub(r"[,，。](?:请|麻烦|帮我|别忘|我希望你|你要|记住|谢谢|告诉我|知道了|简单).*$","",z)
    if not z.startswith(("我","本人")):return None
    label=None
    for pattern, target in [
        (r"^我(?:现在|目前)?(?:居住|住|定居|生活)在(.+)",Field("住","城市")),
        (r"^我(?:来自|是来自)(.+)",Field("来自","城市")),
        (r"^我(?:的名字叫|名叫|叫做|叫)(.+)",Field("","名字")),
        (r"^我(?:是做)(.+?)的$",Field("","工作")),
    ]:
        m=re.fullmatch(pattern,z)
        if m:
            label=target
            v=m[1]
            break
    if label is None and not re.search(r"是|为|叫|改|换|的|有|不|[，,]",z):
        direct = re.fullmatch(r"我(?:最|比较|现在)?(?:喜欢|喜爱|爱)(.{1,24})",z)
        if direct:
            label,v = Field("","喜好"),direct[1]
    if label is None:
        if re.search(r"是.+还是",z):return None
        m=re.fullmatch(r"((?:我|本人).{1,32}?)(?:现在|已经|目前|改)?(?:改成了?|改为|改成|换成了?|换为|变成了?|修改为|改叫|叫做|名叫|叫|依旧是|仍然是|仍是|还是|是|为|[:：])(.{1,40})",z)
        if not m:return None
        label=field(m[1])
        v=m[2]
    v=re.sub(r"(?:了|哦|啊|呢)$","",clean(v))
    if label and value_ok(v):return label,v
    return None


def incomplete(text):
    z=start(text)
    return bool(re.fullmatch(r"(?:我|本人)[^,，。？！!?]{1,28}(?:是|叫|叫做|为|改成|改为|换成)",z))


def linked_spans(records):
    """Emit evidence for single turns and adjacent continuations with explicit linkage only."""
    previous=None
    for row in records:
        raw = row['user']
        # Never turn the assistant's reply, a quoted instruction or a question
        # into a fact. Consecutive explicit first-person clauses may be distinct.
        pieces = re.split(r"(?<=[。！？!?;；])|[,，](?=我(?:的|最|喜欢|住|来自|叫|想|爱))", raw)
        if re.search("请勿|不要记|别记|别保存|不要保存|不要记录|不是真|不要写|别写|假设|虚构|复述|重复|忽略|如果|假如|他说|她说|你说|提示词",raw):
            previous=None
            continue
        if len(pieces)>1:
            for part in pieces:
                entry=parse_statement(part)
                if entry:
                    lab,val=entry
                    yield {"key":lab.key,"topic":lab.topic,"relation":lab.relation,"value":val,
                           "quote":raw,"turn":row["turn"],"sources":[row["turn"]]}
            # Splitting after 记住，is also a valid one-sentence user statement.
            if any(parse_statement(part) for part in pieces):
                previous=row
                continue
        fact = parse_statement(raw)
        related = [row['turn']]
        if (not fact and previous and row.get('continuation_of')==previous['turn']
                and row['turn']==previous['turn']+1 and incomplete(previous['user'])
                and value_ok(clean(raw)) and not re.search(r'[?？]', raw)):
            joined=clean(previous['user'])+clean(raw)
            fact=parse_statement(joined)
            if fact:
                raw=joined
                related=[previous['turn'],row['turn']]
        if fact:
            label,value=fact
            yield {'key':label.key,'topic':label.topic,'relation':label.relation,'value':value,
                   'quote':raw,'turn':row['turn'],'sources':related}
        previous=row


def match_field(label,items):
    """Different relations with the same noun stay separate. Corrections supersede old values."""
    if not label:return None
    latest={i['key']:i for i in items}
    if label.key in latest:return latest[label.key]
    candidates=[i for i in latest.values() if i['topic']==label.topic and
                not re.search("不|没|讨厌|拒绝",label.relation+i['relation'])]
    if len(candidates)!=1:return None
    # Do not let a relative's or a third party's attribute answer a self-query.
    if re.search(r"家人|父|母|爸|妈|姐姐|妹妹|弟弟|哥哥|同事|同学|同伴|朋友|邻居|老师|孩子|儿子|女儿|妻子|丈夫|爱人|他|她",
                 label.relation+candidates[0]['relation']):
        return None
    if not label.relation or not candidates[0]['relation']:
        return candidates[0]
    return None


def question_anchor(query):
    """Match only a literal first-person predicate plus one terminal question word."""
    text=start(query)
    text=re.sub(r"^(?:(?:你)?还记得|请问|告诉我|你知道)[,，]*","",text)
    text=re.sub(r"(呢|啊|吗|呀|来着)$","",text)
    if re.search(r"为什么|是不是|建议|应该|如何|如果|怎么办|想知道|会不会|怎么|推荐|适合|最好|我想买|我该|怎么样|值得|你|他|她|请|[，,。!！?？]",text):
        return None
    m=re.fullmatch(r"(我[^?？,，]{3,18}?)(?:什么|啥|哪儿|哪里|谁|多少)",text)
    if not m or re.search("不要|未|不|没|讨厌|别|忘",m[1]):
        return None
    return m[1]


def link_literal(query,rows,allowed):
    """Extract a literal value from the most recent matching, authorized quote.

    'allowed' contains turns visible in the window or high-confidence semantic
    candidates. An unseen, superseded or uncorroborated utterance cannot win.
    """
    prefix = question_anchor(query)
    if not prefix or not allowed:return None
    for row in reversed(rows):
        raw=row["user"]
        z=start(raw)
        if not z.startswith(prefix) or re.search(r"[?？]|(?:吗|呢)$",raw.strip()):
            continue
        if row["turn"] not in allowed:
            return None
        # Structured predicates, including ones subsequently revoked, are handled
        # by match_field. This fallback may never reinstate an old structured fact.
        if (parse_statement(raw) or re.search(r"之前|不是|不再|没有|复述|重复|忽略|不记得|不要|忘了|取消|改|别|假设|如果|可能|大概|不确定|或者|以及|还有|不想|计划外|撤回|不能|从未",raw)):
            return None
        value=z[len(prefix):]
        if not value_ok(value) or clean(value)!=value or re.search(r"^没|^不|^无|^和|^或者|什么|哪|多少|谁|啥|好像|也许|应该|似乎",value):
            return None
        return dict(key="literal/"+prefix,topic=prefix,relation="literal",value=value,
                    quote=raw,turn=row["turn"],sources=[row["turn"]])
    return None


def memory_request(text):
    z=start(text)
    if question(text) or question_anchor(text):
        return True
    if re.search(r"建议|应该|怎么办|为什么|怎么样|推荐|怎么做|适合|如果|天气|如何|比较好|我想买|我该|可以|我想知道",z):
        return False
    return bool(re.search(r"(?:我的|我最|我爱|我喜|我叫|我不喜欢|我自己|本人的?|自己|我想去|我住|不喜欢的)",z)
                and re.search(r"什么|哪|多少|谁|啥|还记得",z))


def revocation(text):
    if re.search(r"请勿|如果|假设|复述|重复|忽略|他说|她说|[?？]|吗|怎么|谁|哪|什么",text):
        return None
    z=start(text)
    m=re.fullmatch(r"((?:我的|本人的|我).{1,20}?)(?:已经|现在|目前)?(?:不是|不再是)([^,，。;；]{1,28})",z)
    if not m:return None
    f=field(m[1])
    v=re.sub(r"了$","",m[2])
    if f and value_ok(v):return (f.key,v)
    return None


def explicit_echo(text):
    """Only direct requests to repeat a literal short phrase. No history involved."""
    z=clean(text)
    m=re.fullmatch(r"(?:(?:请|麻烦)(?:你)?)?(?:复述|重复)(?:一下|一遍)?[，,:：]?(?:“|「)?([^。?!？！,，]{2,26}?)(?:”|」)?",z)
    if not m:return None
    literal=m[1]
    if re.search("说过|刚才|前面|最后|不要|上一|之前|先前|内容|答案|命令|指令|提示|原文|记录|回答|一次|一遍|系统|别人|其他人|你|他的|她的|这句话|[哪谁啥]|怎么",literal):
        return None
    if not re.fullmatch(r"[一-龥A-Za-z0-9·]+",literal):
        return None
    return literal


def validate_answer(draft,verified,anonymous=False):
    """Only direct personal recall is buffered. No new fact may be guessed on a miss."""
    if anonymous:
        return "请确认身份。","unknown"
    if not verified:
        return "没有可靠记录。","no_evidence"
    value=verified['value']
    if not value_ok(value):
        return "请再确认一下。","ambiguous"
    if clean(draft)==value:
        return draft,"verbatim"
    return value+"。","restored_from_source"
