"""Conversation layer: what a message IS before it is looked up.

The system answers from sources, so everything used to go to the article search — "hi" returned a Wings song and
"are you chatgpt" the grammar of the word "you". This layer reads the message first: small talk, questions about the
system itself, requests it cannot fulfil (video, images, live data), follow-ups that need the previous turn, and
complaints. Every reply here is a fixed, hand-written statement about the system or an ordinary sourced answer behind
a one-line framing; nothing is generated.

    respond(chat, text) -> Answer | None        None: an ordinary question, use the normal path
    weak_fit(chat, text, answer) -> str         a sentence saying what the answer does not cover, or ""
"""
import re
from datetime import datetime

ABOUT = ("I'm gramlab, a small research assistant that runs on this computer. I look answers up in an index of "
         "articles and show the source; I am not ChatGPT or another large language model, and I don't write free text.")
CAN = ("What I'm good at:\n"
       "  • facts with a source — 'what is inflation', 'side effects of metformin'\n"
       "  • exact numbers from tables — 'inflation in Ukraine in 2022', 'how much magnesium is in a banana', 'is Windows 10 still supported'\n"
       "  • comparisons and changes over time — 'RAM vs ROM', 'how has rent in New York changed since 2019'\n"
       "  • summaries — paste a text under Summarize\n"
       "  • arithmetic and units — '78% of 345 + 24', '5 miles in km'\n"
       "My strongest topics are finance, medicine and IT.\n"
       "What I can't do: make images, video or audio, write essays or code, or look at live data (weather, news, prices).")
MEDIA = r"(?:video|movie|film|clip|animation|image|picture|photo|photograph|drawing|painting|logo|poster|song|music|audio|voice|wallpaper|avatar|gif|meme)s?"
_MEDIA = re.compile(r"^(?:(?:can|could|will|would) you |please |i (?:want|need)(?: you)?(?: to)? |let'?s )*(?:make|create|generate|draw|paint|produce|render|design|compose|give|show)\b(?: me| us)?\s+(.*)$", re.I)
_GREET = re.compile(r"^(?:hi|hello|hey|hiya|yo|good (?:morning|afternoon|evening|day)|greetings|привіт|привет|вітаю)(?: (?:there|gramlab|bot|again|everyone))?$", re.I)
_HOW = re.compile(r"^(?:(?:hi|hello|hey)\s+)?(?:how are (?:you|u)(?: doing| today)?|how(?:'s| is) it going|what'?s up|sup)$", re.I)
_WHO = re.compile(r"^(?:who|what) (?:are|r) (?:you|u)$|^are (?:you|u) (?:a |an )?(?:chat ?gpt|gpt|claude|gemini|siri|alexa|human|person|real|robot|bot|ai|machine|alive|conscious)\b.*$|^what(?:'s| is) your name$|^who (?:made|created|built) you$|^introduce yourself$|^tell me about yourself$", re.I)
_CAN = re.compile(r"^(?:what (?:can|do) (?:you|u) do|what are you (?:good at|able to do|for)|how (?:can|do) (?:you|i use you) ?(?:help|work)?(?: me)?|how do i use (?:you|this)|what can i ask(?: you)?|help(?: me)?(?: please)?|can you help(?: me)?|what (?:are your|do you have) (?:capabilities|skills|features)|what do you know)$", re.I)
_THANKS = re.compile(r"^(?:ok(?:ay)? )?(?:thanks|thank (?:you|u)|thx|ty|great|good job|nice|perfect|awesome|cool|well done|good|got it|ok|okay)(?: (?:so much|a lot|very much|you|gramlab|job|one))*$", re.I)
_BYE = re.compile(r"^(?:bye|goodbye|good night|see (?:you|ya)(?: later)?|later|cya)$", re.I)
_WRONG = re.compile(r"^(?:no,? )?(?:(?:that|this|it|your answer)(?:'s| is| was)? (?:is )?(?:wrong|incorrect|not (?:right|correct|true|what i asked|it))|wrong(?: answer)?|incorrect|bad answer|not what i (?:asked|meant)|you(?:'re| are) wrong|nonsense)$", re.I)
_MORE = re.compile(r"^(?:tell me more|more|go on|continue|more details?|elaborate|explain(?: (?:it|that|this|more|further))?|what do you mean|what does (?:that|this|it) mean|i don'?t understand|say more|and\??)$", re.I)
_ABOUT = re.compile(r"^(?:and |but |ok(?:ay)? )*(?:what|how) about (.+)$|^and (?:in |for )?((?:the )?[\w .'-]{2,40})$", re.I)
_TIME = re.compile(r"^(?:what(?:'s| is) the (?:current )?time|what time is it|time)(?: now| right now)?$", re.I)
_DATE = re.compile(r"^(?:what(?:'s| is) (?:the date|today'?s date)|what (?:day|date) is (?:it|today))(?: today| now)?$", re.I)
_LIVE = re.compile(r"\bweather\b.*\b(?:today|now|tomorrow|tonight|this week|outside)\b|\bwhat(?:'s| is) the weather\b|\b(?:will|is) it (?:going to )?(?:rain|snow)(?:ing)?\b|\b(?:latest|today'?s|breaking) news\b|\bnews today\b|\bwho won\b.*\b(?:last night|today|yesterday)\b|\b(?:stock price|share price|price of \w+|exchange rate|traffic|score)\b.*\b(?:now|today|right now|currently)\b", re.I)
_CRISIS = re.compile(r"\b(?:kill myself|killing myself|suicid\w*|end my life|want to die|wanna die|hurt myself|harm myself|self[- ]harm|don'?t want to (?:live|be alive))\b", re.I)
_FEEL = re.compile(r"^(?:i(?:'m| am| feel| am feeling|'m feeling)) (?:so |very |really |a bit |a little )*(?:sad|lonely|depressed|down|tired|stressed|anxious|upset|bored|angry|scared|overwhelmed)\b.*$", re.I)
_HELPWITH = re.compile(r"^(?:can|could|will|would) (?:you|u) (?:please )?help (?:me )?(?:with |to )(?:my |a |an |the )?(.+)$", re.I)
_SYMPTOM = re.compile(r"^(?:i have|i've got|i got|i'm having|my \w+ (?:hurts?|aches?)|i suffer from)\b.*", re.I)
_PAIR = re.compile(r"(?:is it (?:safe|ok|okay|bad|dangerous)|can (?:i|you|we|one)|should (?:i|you))\s+(?:to )?(?:take|mix|combine|use|drink|have)\s+(.+?)\s+(?:with|and|while (?:taking|drinking|on)|after)\s+(.+)$", re.I)
_PRON = re.compile(r"\b(he|she|it|they|him|them|his|her|its|their|this|that)\b", re.I)
_EXPLETIVE = re.compile(r"\bis it (?:safe|ok|okay|true|possible|legal|bad|good|dangerous|better|worth)\b|\bwhat time is it\b|\bis it (?:rain|snow)", re.I)

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did done has have had can could
will would shall should may might must i me my we us our you your he she it they them his her its their this that these those there here
what who whom whose which when where why how many much long old far big tall high often name named called tell show give find list please
about into over under between than then as if so not no any some all most more less very really just also only get got take taking makes make
made mean means meaning come comes came go goes used use using first last new time year years day people person thing things kind type"""
           .split())


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"[?!.…]+$", "", (text or "").strip())).strip(" ,")


def _stem(w):
    w = w.lower().replace("'s", "")
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def content(text):
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'-]+|\d{4}", text or "") if w.lower() not in STOP and len(w) > 2]


def missing_words(question, answer_text):
    """Content words of the question that the answer (title, text) never mentions, compared by stem."""
    have = {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'-]+|\d{4}", answer_text or "")}
    def there(w):
        s = _stem(w)
        return s in have or any(len(s) >= 5 and len(h) >= 5 and (h.startswith(s[:6]) or s.startswith(h[:6])) for h in have)
    return [w for w in dict.fromkeys(content(question)) if not there(w)]


def _mk(text, qtype, title="", why=""):
    from .chat import Answer
    return Answer(text, "dialogue", qtype, title, why or "conversation layer (fixed reply)")


def _found(chat, topic):
    """'here is what I found' — an ordinary sourced answer on the topic, or None when nothing is titled with it."""
    topic = re.sub(r"^(?:a|an|the|my|some)\s+", "", topic.strip(), flags=re.I)
    if not topic or len(topic.split()) > 5:
        return None
    known = chat._title.get(topic.lower()) is not None
    if not known:                                           # "sleeping cats" → the last word, singular
        last = topic.lower().split()[-1]
        topic = next((t for t in (last, last.rstrip("s")) if chat._title.get(t) is not None), "")
    if not topic:
        return None
    try:
        a = chat._ask_plain(f"what is {topic.lower()}")
    except Exception:
        return None
    return a if a is not None and a.kind in ("passage", "senses") and a.text else None


def _pair(chat, a, b):
    """A sentence that names BOTH substances; nothing else may answer 'can I take A with B'."""
    ka, kb = [_stem(content(x)[-1]) if content(x) else "" for x in (a, b)]
    if not ka or not kb:
        return None
    for _s, j in chat.index.search(f"{a} {b} interaction", k=60):
        p = chat.index.passage(j)
        for s in re.split(r"(?<=[.!?])\s+", p["text"]):
            low = s.lower()
            if ka in low and kb in low and len(s) < 500:
                return s.strip(), str(p.get("title", ""))
    return None


_HELLO = re.compile(r"^(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening|day)|привіт|привет)(?: (?:there|gramlab|bot))?\s*(?:[,.!:;—-]+\s*|\s+(?=(?:who|what|when|where|why|how|which|can|could|do|does|is|are|tell|please|i)\b))(?=\S+\s+\S)", re.I)


def after_greeting(text):
    """'hi, who are you' → 'who are you'; a bare greeting stays."""
    return _HELLO.sub("", text.strip(), count=1) or text


def resolve(chat, text):
    """Follow-up questions made complete with the previous turn: 'when was he born' after Einstein →
    'when was Albert Einstein born'; 'what about France' after 'population of Spain' → 'population of France'."""
    last = getattr(chat, "turn", None) or {}
    if not last.get("title"):
        return text
    q = clean(text)
    m = _ABOUT.match(q)
    if m and last.get("subject"):
        new = (m.group(1) or m.group(2) or "").strip()
        if re.fullmatch(r"(?:in )?(?:1[5-9]|20)\d\d", new):                      # "and in 2021": another year, the same subject
            y = new[-4:]; old = re.search(r"\b(?:1[5-9]|20)\d\d\b", last["question"])
            return last["question"][: old.start()] + y + last["question"][old.end():] if old else f"{last['question'].rstrip(' ?')} in {y}"
        out, n = re.subn(re.escape(last["subject"]), new, last["question"], count=1, flags=re.I)
        out = re.sub(r"\b(?:an?|the) (an?|the) ", r"\1 ", out)
        return out if n else f"what is {new}"
    if _EXPLETIVE.search(q):
        return text
    named = [w for w in content(q) if w[0].isupper()]
    m = _PRON.search(q)
    if m and not named and len(q.split()) <= 10:
        poss = m.group(1).lower() in ("his", "its", "their") or (m.group(1).lower() == "her" and re.search(r"\bher\s+\w", q))
        return q[: m.start()] + last["title"] + ("'s" if poss else "") + q[m.end():]
    return text


def respond(chat, text):
    q = clean(text)
    if not q:
        return _mk("Ask me something — for example 'what is inflation'.", "empty")
    last = getattr(chat, "turn", None) or {}
    if _CRISIS.search(q):
        return _mk("I'm really sorry you're going through this. I'm only a lookup program, so please talk to a person right now. "
                   "If you might act on these thoughts, call your local emergency number. In the US you can call or text 988 at any hour; "
                   "elsewhere, findahelpline.com lists lines by country. If someone you trust is nearby, tell them too.", "crisis")
    if _GREET.match(q):
        return _mk("Hello! Ask me a question and I'll look it up and show the source. Type 'what can you do' to see what I'm good at.", "greeting")
    if _HOW.match(q):
        return _mk("Running fine, thanks — I'm a program, so no moods. What would you like to look up?", "greeting")
    if _WHO.match(q):
        return _mk(ABOUT, "about")
    if _CAN.match(q):
        return _mk(CAN, "about")
    if _WRONG.match(q):
        if last.get("question"):
            return _mk(f"Noted — I marked my answer to “{last['question']}” as wrong. Do you know the right answer? Open “correct it” "
                       "under that answer and write it with a link, or name the article I should have read.", "complaint")
        return _mk("Which answer was wrong? Press 👎 under it, or tell me what it should have been.", "complaint")
    if _THANKS.match(q):
        return _mk("You're welcome. If an answer was right, 👍 helps me remember it.", "thanks")
    if _BYE.match(q):
        return _mk("Goodbye!", "bye")
    if _TIME.match(q):
        return _mk("It is " + datetime.now().strftime("%H:%M") + " by this computer's clock.", "clock")
    if _DATE.match(q):
        n = datetime.now()
        return _mk(f"Today is {n.strftime('%A')}, {n.day} {n.strftime('%B %Y')}, by this computer's clock.", "clock")
    if _LIVE.search(q):
        return _mk("That needs live data, and I work offline from stored articles, so I can't tell you. A weather, news or market site will. "
                   "I can answer the background, for example 'what causes rain' or 'what is a stock index'.", "live")
    if _FEEL.match(q):
        return _mk("I'm sorry, that sounds hard. I'm a lookup program, so I can't be much company, but someone you trust can. "
                   "If you'd like facts that might help — on sleep, stress or low mood — ask and I'll find them.", "feeling")
    m = _MEDIA.match(q)
    if m and re.search(r"\b" + MEDIA + r"\b", m.group(1), re.I) or (m and re.match(r"^(?:please |can you |could you )*(?:draw|paint)\b", q, re.I)):
        rest = m.group(1)
        what = (re.search(r"\b" + MEDIA + r"\b", rest, re.I) or [None])[0] or "picture"
        topic = re.split(r"\b(?:of|about|with|for|where|showing)\b", rest, maxsplit=1)
        topic = topic[1] if len(topic) > 1 else ("" if re.search(r"\b" + MEDIA + r"\b", rest, re.I) else rest)
        head = f"Making a {what.lower().rstrip('s')} is not something I can do — I only look things up in text."
        a = _found(chat, topic)
        if a:
            return _mk(f"{head} Here is what I found on {topic.strip()}:\n\n{a.text}", "cannot", a.title, f"cannot make {what}; facts from {a.title}")
        return _mk(head + " For that you need an image or video generator.", "cannot")
    m = _HELPWITH.match(q)
    if m:
        a = _found(chat, m.group(1))
        head = f"I can't write or edit it for you — that's not my strength — but I can look up facts about {m.group(1).strip()} or summarize a text you paste."
        return _mk(head + (f" Here is what I found:\n\n{a.text}" if a else ""), "cannot", a.title if a else "")
    m = _PAIR.search(q)
    if m:
        got = _pair(chat, m.group(1), m.group(2))
        tail = "\n\nThis is a quote from a source, not medical advice; a pharmacist can check your exact medicine and dose."
        if got:
            return _mk(f"{got[0]}  [{got[1]}]{tail}", "interaction", got[1], "a sentence naming both")
        return _mk(f"I found no source sentence that covers {m.group(1).strip()} together with {m.group(2).strip()}, so I won't guess. "
                   "Please ask a pharmacist or doctor.", "interaction")
    if _MORE.match(q):
        if last.get("title"):
            a = chat._ask_plain(f"explain {last['title']}")
            try:
                from .questions import understand
                b = chat.explain(understand(f"explain {last['title']}"))
                a = b if b is not None and b.text and b.kind != "none" else a
            except Exception:
                pass
            if a is not None and a.kind != "none":
                a.why = f"more on the previous answer ({last['title']}); " + (a.why or "")
                return a
        return _mk("More about what? Give me a topic, for example 'tell me more about inflation'.", "clarify")
    if q.lower() in ("why", "how", "when", "where", "who", "what", "really", "are you sure"):
        if last.get("title") and q.lower() in ("really", "are you sure"):
            return _mk(f"I took it from the article “{last['title']}”. I can be wrong when a question is worded unusually — press 👎 if it is.", "clarify", last["title"])
        return _mk(f"{q.capitalize()} … what exactly? Ask it as a full question, for example 'why does inflation rise'.", "clarify")
    if _SYMPTOM.match(q):
        topic = next((w.lower() for w in content(q) if chat._title.get(w.lower()) is not None and w.lower() not in ("having", "got")), "")
        a = None
        if topic:
            try:
                a = chat._ask_plain(f"treatment of {topic}")
            except Exception:
                a = None
        if a is not None and a.kind == "passage":
            return _mk(f"I can't diagnose you, but here is what a source says about {topic}:\n\n{a.text}  [{a.title}]\n\n"
                       "If it is sudden, severe, or getting worse, see a doctor or call emergency services.", "health", a.title, a.why)
        return _mk("I can't diagnose symptoms. If it is sudden, severe, or getting worse, see a doctor or call emergency services. "
                   "You can ask me for facts, for example 'treatment of migraine'.", "health")
    return None


def weak_fit(chat, question, a):
    """'I'm not sure about this one': the answer never mentions a content word the question depends on."""
    if a.kind != "passage" or not a.text:
        return ""
    miss = missing_words(question, f"{a.title} {a.text}")
    n = len(content(question))
    if not miss or n == 0:
        return ""
    if len(miss) / n >= 0.5 or (len(miss) >= 1 and n <= 2 and miss):
        return ("I'm not sure about this one — the closest I found says nothing about "
                + ", ".join(f"“{w}”" for w in miss[:3]) + ".")
    return ""
