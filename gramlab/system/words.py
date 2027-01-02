"""The past form of an English verb."""

IRREGULAR_PAST = {"be": "was", "have": "had", "do": "did", "go": "went", "say": "said", "make": "made", "take": "took", "come": "came",
                  "see": "saw", "know": "knew", "get": "got", "give": "gave", "find": "found", "think": "thought", "tell": "told",
                  "become": "became", "leave": "left", "feel": "felt", "bring": "brought", "begin": "began", "keep": "kept", "hold": "held",
                  "write": "wrote", "stand": "stood", "hear": "heard", "let": "let", "mean": "meant", "set": "set", "meet": "met",
                  "run": "ran", "pay": "paid", "sit": "sat", "speak": "spoke", "lie": "lay", "lead": "led", "read": "read", "grow": "grew",
                  "lose": "lost", "fall": "fell", "send": "sent", "build": "built", "understand": "understood", "draw": "drew",
                  "break": "broke", "spend": "spent", "cut": "cut", "rise": "rose", "drive": "drove", "buy": "bought", "wear": "wore",
                  "choose": "chose", "seek": "sought", "throw": "threw", "catch": "caught", "deal": "dealt", "win": "won", "forget": "forgot",
                  "put": "put", "show": "showed", "strike": "struck", "sell": "sold", "teach": "taught", "fight": "fought", "shake": "shook",
                  "ride": "rode", "bear": "bore", "bid": "bade", "forbid": "forbade", "sing": "sang", "swear": "swore", "hide": "hid"}


def past(verb):
    v = verb.lower()
    if v in IRREGULAR_PAST:
        return IRREGULAR_PAST[v]
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and len(v) > 2 and v[-2] not in "aeiou":
        return v[:-1] + "ied"
    if len(v) <= 4 and v[-1] not in "aeiouwxy" and v[-2] in "aeiou" and v[-3] not in "aeiou" and v[-2:] not in ("en", "on", "er", "el", "et", "it"):
        return v + v[-1] + "ed"
    return v + "ed"
