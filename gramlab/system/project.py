"""Projects — a focused, permanent collector that learns what is relevant.

A project is a topic you describe with a few seed phrases ("new york real estate", "nyc housing", "inheritance tax
rates 2026", "taxes new york"). While it is switched on, a background loop:

  1. asks Wikipedia's search for each seed (and later for learned terms) → candidate articles;
  2. reads a candidate; a relevance gate scores it against the project's vocabulary (seed words plus the distinctive
     words of pages already accepted; words from pages you rejected count against);
  3. keeps an accepted page as a record of the project's data module (<data>/modules/<project>/<project>.jsonl, so it
     is a shard like any other: tier 2 for Wikipedia, 1 for official statistics/government/central-bank sites, 3 else),
     rebuilds the shard every few pages, and
  4. expands: the article's outgoing links and its external references on allowed domains join the frontier, ranked
     by the gate's score of their anchor/title, and the new distinctive words become search terms.

Learning is explicit and inspectable: the vocabulary (term → weight) is stored with the project; 👍/👎 on a found
page moves it; the frontier and the visited log are files you can read. Nothing is fetched twice; one request per
domain per `delay` seconds; robots.txt is honoured; only allowed domains are fetched (Wikipedia and an allow-list of
statistics, government, central-bank and regulator sites by default — add your own).
"""
from __future__ import annotations

import json
import socket
import os
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter
from pathlib import Path

STOP = set("""the a an of in on at to for and or is are was were be been by with from as that this it its into than then
which who where when also most more very large small new old first about often known many some such other has have had
not no but if so than too can may will would should could their there these those they them he she his her we our you
your i one two three per cent percent year years over under between after before during within without while each
all any both few more most other some such only own same so than too very s t just don now d ll m o re ve y ain
aren couldn didn doesn hadn hasn haven isn ma mightn mustn needn shan shouldn wasn weren won wouldn""".split())

DEFAULT_DOMAINS = [
    "wikipedia.org", "bls.gov", "census.gov", "bea.gov", "fred.stlouisfed.org", "federalreserve.gov", "newyorkfed.org",
    "irs.gov", "tax.ny.gov", "nyc.gov", "ny.gov", "labor.ny.gov", "osc.state.ny.us", "cbo.gov", "treasury.gov", "sec.gov",
    "fhfa.gov", "hud.gov", "huduser.gov", "worldbank.org", "imf.org", "oecd.org", "ecb.europa.eu", "bankofengland.co.uk",
    "ons.gov.uk", "eurostat.ec.europa.eu", "censtatd.gov.hk", "singstat.gov.sg", "stat.go.jp", "nih.gov", "fda.gov",
    "cdc.gov", "who.int", "europa.eu", "nber.org", "brookings.edu", "urban.org", "taxpolicycenter.org", "taxfoundation.org",
]
TIER1 = re.compile(r"\.gov(\.|$)|\.gov\.|stlouisfed|federalreserve|newyorkfed|ecb\.europa|bankofengland|ons\.gov|eurostat|worldbank|imf\.org|oecd\.org|sec\.gov|who\.int|europa\.eu", re.I)
# Wikimedia wants a descriptive User-Agent with a contact and rejects browser-like strings from scripts (429);
# statistics sites do the opposite (403 to anything that is not a browser). Two agents, chosen by host.
UA = {"User-Agent": "gramlab-collector/0.1 (https://github.com/furevych/gramlab; personal research tool; one request per 10 s)"}
UA_BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.8"}


def words(text: str):
    return [w for w in re.findall(r"[a-z][a-z'-]{2,}", text.lower()) if w not in STOP]


def domain_of(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.lower().split(":")[0]


def online() -> bool:
    """Does the connection itself work? (tells a dead site from a sleeping network)"""
    try:
        socket.create_connection(("en.wikipedia.org", 443), timeout=6).close()
        return True
    except OSError:
        return False


def allowed(url: str, domains) -> bool:
    d = domain_of(url)
    return any(d == x or d.endswith("." + x) for x in domains)


class Project:
    lead_lookup = None          # set by the app: title → the article's lead text from the local index (no network)

    def __init__(self, data_dir: Path, name: str):
        self.d = Path(data_dir)
        self.name = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
        self.dir = self.d / "projects" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.mod_dir = self.d / "modules" / self.name
        self.state_path = self.dir / "project.json"
        self.state = {"name": self.name, "seeds": [], "exclude": [], "must": [], "topic_words": [], "title_rule": True, "domains": list(DEFAULT_DOMAINS), "enabled": False, "delay": 10,
                      "threshold": 0.18, "max_pages": 400, "vocab": {}, "negative": {}, "accepted": 0, "rejected": 0,
                      "fetched": 0, "created": time.strftime("%Y-%m-%d %H:%M"), "last": "", "log": []}
        if self.state_path.exists():
            self.state.update(self._load_state())
        self.frontier_path, self.visited_path = self.dir / "frontier.jsonl", self.dir / "visited.jsonl"
        self._last_hit = {}
        self._robots = {}

    # ------------------------------------------------------------------ persistence
    _save_lock = threading.Lock()

    def _load_state(self):
        """project.json, or its last good copy if the file is damaged (a crash mid-write used to kill the collector)."""
        for path in (self.state_path, self.state_path.with_suffix(".json.bak")):
            try:
                with open(path, encoding="utf-8") as f:          # closed at once: an open handle blocks os.replace on Windows
                    return json.load(f)
            except FileNotFoundError:
                continue
            except Exception as e:
                try:
                    damaged = self.dir / f"project.damaged-{time.strftime('%Y%m%d-%H%M%S')}.json"
                    if path == self.state_path and not damaged.exists():
                        os.replace(path, damaged)
                except Exception:
                    pass
                print(f"[project {self.name}] {path.name} unreadable ({e}); trying backup", flush=True)
        return {}

    def save(self):
        """Atomic: write a temp file, keep the previous version as .bak, then replace — a kill mid-write or two
        threads saving at once can no longer leave a half-written project.json."""
        self.state["log"] = self.state["log"][-60:]
        with Project._save_lock:
            tmp = self.state_path.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, ensure_ascii=False, indent=1)
            if self.state_path.exists():
                try:
                    os.replace(self.state_path, self.state_path.with_suffix(".json.bak"))
                except Exception:
                    pass
            for attempt in range(6):                      # Windows: a reader holding the file for a moment → retry
                try:
                    os.replace(tmp, self.state_path); break
                except PermissionError:
                    if attempt == 5:
                        with open(self.state_path, "w", encoding="utf-8") as f:
                            json.dump(self.state, f, ensure_ascii=False, indent=1)
                        try:
                            os.remove(tmp)
                        except Exception:
                            pass
                    else:
                        time.sleep(0.25)

    def log(self, msg):
        self.state["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
        self.state["last"] = time.strftime("%Y-%m-%d %H:%M")

    def frontier(self):
        if not self.frontier_path.exists():
            return []
        with open(self.frontier_path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def visited(self):
        """Judged pages (accepted / rejected / duplicate / added). Fetch errors are not final: they may be retried."""
        if not self.visited_path.exists():
            return set()
        out = set()
        with open(self.visited_path, encoding="utf-8") as fv:
          for l in fv:
            if l.strip():
                r = json.loads(l)
                if not str(r.get("verdict", "")).startswith("error"):
                    out.add(r["url"])
        return out

    def requeue_errors(self):
        """Pages that failed for a transient reason (connection lost, timeout, 429) go back into the queue."""
        if not self.visited_path.exists():
            return 0
        items, seen = [], set()
        with open(self.visited_path, encoding="utf-8") as fv:
            for l in fv:
                if not l.strip():
                    continue
                r = json.loads(l)
                v = str(r.get("verdict", ""))
                if v.startswith("error") and any(k in v for k in ("getaddrinfo", "timed out", "429", "Too Many", "reset", "refused", "unreachable")) and r["url"] not in seen:
                    seen.add(r["url"]); items.append({"url": r["url"], "title": r.get("title", ""), "why": "", "from": "retry"})
        n = self.push(items) if items else 0
        if n:
            self.log(f"re-queued {n} page(s) that failed while offline or throttled"); self.save()
        return n

    def push(self, items):
        """Add candidates (url, title, why) not seen before; the frontier is re-ranked on each tick."""
        seen = self.visited() | {f["url"] for f in self.frontier()}
        new = []
        for it in items:
            u = canonical_url(it["url"])
            if u in seen or not allowed(u, self.state["domains"]):
                continue
            seen.add(u)
            it = dict(it, url=u, score=self.gate_text(it.get("title", "") + " " + it.get("why", ""))["score"])
            # a prior from the LOCAL index: the candidate's own lead (Wikipedia titles are all there) is judged by the
            # same gate before any fetch slot is spent — "Byte-pair encoding" passes on its opening, "Cell wall" does not
            lead = ""
            if Project.lead_lookup and it.get("title") and "wikipedia.org" in u:
                try:
                    lead = Project.lead_lookup(it["title"]) or ""
                except Exception:
                    lead = ""
            if lead:
                g = self.gate_text(lead, title=it["title"])
                it["prior"] = round(g["score"], 3)
                if g["score"] <= 0:
                    continue                                       # judged on its own lead: off topic, no slot spent
                it["score"] = max(it["score"], g["score"])
            elif it["score"] <= 0 and it.get("title") and not self.title_ok(it["title"]) and not str(it.get("from", "")).startswith("search:"):
                continue                                           # no lead to judge: an off-topic title is not worth a slot
            new.append(it)
        if new:
            with open(self.frontier_path, "a", encoding="utf-8") as f:
                for it in new:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
        return len(new)

    def push_back(self, it):
        """Return a page to the queue as it is, with its counters (push() would treat it as a new candidate)."""
        with open(self.frontier_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    def pop(self):
        fr = self.frontier()
        if not fr:
            return None
        for it in fr:                                     # re-score with the current vocabulary; a lead prior is a floor
            it["score"] = max(self.gate_text(it.get("title", "") + " " + it.get("why", ""))["score"], float(it.get("prior", 0) or 0))
        # prune what will never be fetched usefully: zero prior, off-topic title, not from a search
        keep = [it for it in fr if it["score"] > 0 or str(it.get("from", "")).startswith("search:") or not it.get("title") or (self.title_ok(it["title"]) and "prior" not in it)]
        if len(keep) < len(fr):
            self.log(f"queue pruned: {len(fr) - len(keep)} off-topic candidates dropped, {len(keep)} kept")
        fr = keep
        if not fr:
            with open(self.frontier_path, "w", encoding="utf-8") as f:
                pass
            return None
        fr.sort(key=lambda x: -x["score"])
        top, rest = fr[0], fr[1:]
        with open(self.frontier_path, "w", encoding="utf-8") as f:
            for it in rest:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        return top

    def mark_visited(self, url, verdict, score, title=""):
        with open(self.visited_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"url": url, "verdict": verdict, "score": round(score, 3), "title": title, "ts": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ relevance gate
    def seed_vocab(self):
        v = Counter()
        for s in self.state["seeds"]:
            for w in words(s):
                v[w] += 2.0
            for a, b in zip(words(s), words(s)[1:]):
                v[a + " " + b] += 3.0                     # bigrams carry the topic ("real estate", "inheritance tax")
        return v

    def vocab(self):
        v = self.seed_vocab()
        # the topic words and must-phrases you declared are the topic as much as the seeds are: without them the
        # learned vocabulary drifted to what accepted pages happened to share (park, avenue, street) and
        # "Rent regulation in New York" scored below a Queens neighbourhood
        seedv = set(v)
        for t in list(self.state.get("topic_words", [])) + list(self.state.get("must", [])):
            tw = words(t)
            for w in tw:
                if w not in seedv:                      # a seed word already counts; weight 1, so the vocabulary mass stays close
                    v[w] = max(v[w], 1.0)
            for a, b in zip(tw, tw[1:]):
                if a + " " + b not in seedv:
                    v[a + " " + b] = max(v[a + " " + b], 1.5)
        for w, x in self.state["vocab"].items():
            v[w] += float(x)
        return v

    def title_ok(self, title: str) -> bool:
        """What the page is *about* must be on topic: its title carries a topic word (seed words that are not the
        shared place words, plus the `topic_words` you add: rent, landlord, property, zoning …) or a must-mention
        phrase. 'Middletown, New York' fails; 'Rent regulation in New York' and 'Article 7A of the NYC housing code' pass."""
        tl = (title or "").lower()
        if not tl:
            return True
        seeds = self.state["seeds"]
        counts = Counter(w for sd in seeds for w in set(words(sd)))
        PLACE = {"united", "states", "state", "us", "usa", "america", "american", "new", "york", "city", "national", "federal", "world", "international", "global", "north", "south", "east", "west", "europe", "european", "kingdom", "republic"}
        topic = ({w for w, c in counts.items() if c == 1} - PLACE) | {w.lower() for w in self.state.get("topic_words", [])}
        tw = set(words(tl)) | {t.rstrip("s") for t in words(tl)}
        if any(w in tw or w.rstrip("s") in tw for w in topic):
            return True
        return any(m.lower() in tl for m in self.state.get("must", []) if m)

    def gate_text(self, text: str, title: str = None):
        """Relevance of a text: weighted overlap with the project vocabulary (bigrams count double), minus negatives,
        normalised by the vocabulary mass — 0..1-ish; the threshold decides."""
        v = self.vocab()
        if not v:
            return {"score": 0.0, "hits": []}
        ws = words(text)
        bag = Counter(ws)
        for a, b in zip(ws, ws[1:]):
            bag[a + " " + b] += 1
        hits = [(w, v[w]) for w in v if bag.get(w)]
        pos = sum(x * min(3, bag[w]) for w, x in hits)
        # anchor: a page must touch the seeds themselves — a seed bigram ("real estate", "inheritance tax") or words
        # from two different seeds — before learned words can carry it
        seeds = self.state["seeds"]
        bigram_hit = any(bag.get(a + " " + b) for sd in seeds for a, b in zip(words(sd), words(sd)[1:]))
        # distinctive seed words: those in exactly one seed ("york" shared by several seeds says nothing by itself)
        counts = Counter(w for sd in seeds for w in set(words(sd)))
        seed_hits = sum(1 for sd in seeds if any(bag.get(w) and counts[w] == 1 for w in words(sd)))
        # the seeds are facets that must intersect: the shared words (new york — in several seeds) are the place,
        # the distinctive words are the topics. A page must touch the place and a topic, or two topics;
        # "real estate" alone would admit every real-estate article on earth
        shared = [w for w, c in counts.items() if c >= 2]
        shared_hit = any(bag.get(w) for w in shared) or any(bag.get(a + " " + b) for sd in seeds for a, b in zip(words(sd), words(sd)[1:]) if counts[a] >= 2 and counts[b] >= 2)
        # with a place facet present, the place is required: "Taxation in Colombia" hits two tax seeds and is not ours
        ok = (shared_hit and (seed_hits >= 1 or bigram_hit)) if shared else (seed_hits >= 2 or bigram_hit)
        if not ok:
            pos *= 0.15
        low = text.lower()
        # hard rules you set: exclude words disqualify a page when they are in its *title or opening* (what the page is
        # about — "Greenwich Village" deep in a housing article is not a reason to drop it); must-mention phrases must
        # appear anywhere
        head = low[:400]
        if any(x and re.search(r"(?<![a-z])" + re.escape(x.lower()) + r"(?:s|es)?(?![a-z])", head) for x in self.state.get("exclude", [])):   # whole words: 'bus' is not 'business'
            return {"score": 0.0, "hits": [], "excluded": True}
        must = [x for x in self.state.get("must", []) if x]
        if title is not None and self.state.get("title_rule", True) and not self.title_ok(title):
            # the title says nothing — but a page whose OPENING carries two different must/topic phrases is about the
            # topic anyway ("Byte-pair encoding" opens with tokens and language models): rescued, not dropped
            topic = [w.lower() for w in self.state.get("topic_words", [])] + [m.lower() for m in must]
            opening_hits = {w for w in topic if w and w in low[:600]}
            if len(opening_hits) < 2:
                return {"score": 0.0, "hits": [], "off_topic_title": True}
        if must and not any(re.search(r"(?<![a-z])" + re.escape(x.lower()) + r"(?![a-z])", low) for x in must):   # whole words too
            return {"score": 0.0, "hits": [], "must_missing": True}
        # a second, independent requirement — typically the place: nyc-housing needs housing words AND one of
        # (new york, brooklyn, nycha …) or it accepts a Hong Kong estate from a "public housing" category
        also = [x for x in self.state.get("also", []) if x]
        if also and not any(re.search(r"(?<![a-z])" + re.escape(x.lower()) + r"(?![a-z])", low) for x in also):
            return {"score": 0.0, "hits": [], "also_missing": True}
        neg = sum(float(x) * min(3, bag[w]) for w, x in self.state["negative"].items() if bag.get(w))
        # negatives are learned from every rejected page, so after thousands of rejections they outweigh the topic
        # vocabulary several times over (nyc-housing: 1,255 vs 218) and zeroed "Rent regulation in New York".
        # They may halve a score, never sink it: a page is dropped by the hard rules or by a weak positive side
        neg = min(neg, 0.5 * pos)
        mass = sum(v.values()) + 1e-9
        score = max(0.0, (pos - neg) / mass)
        return {"score": round(score, 3), "hits": sorted(hits, key=lambda h: -h[1])[:12]}

    NEG_KEEP = 300

    def prune_negatives(self):
        """The negative list keeps only its strongest entries; the rest is forgotten. Without this it grew by every
        rejected page (7,390 words after 3,600 rejections) and became a list of ordinary English."""
        neg = self.state.get("negative", {})
        if len(neg) > self.NEG_KEEP:
            self.state["negative"] = dict(sorted(neg.items(), key=lambda kv: -float(kv[1]))[: self.NEG_KEEP])

    def learn_from(self, text: str, good: bool, weight: float = 1.0):
        """Distinctive words of a page move the vocabulary: accepted pages add their top terms (small weights, capped),
        rejected or 👎 pages add to the negatives. Seeds never change."""
        ws = words(text)
        if not ws:
            return []
        c = Counter(ws)
        top = [w for w, n in c.most_common(60) if n >= 2 and len(w) > 3][:20]
        tgt = self.state["vocab"] if good else self.state["negative"]
        if good and weight < 2.0:
            # a word steers the search only once two accepted pages share it (one odd page cannot set the course),
            # and never when it is the topic's background — present in most accepted pages (york, city) — or a seed word
            pend = self.state.setdefault("pending", {})
            self.state["learn_pages"] = self.state.get("learn_pages", 0) + 1
            n_acc = max(1, self.state["learn_pages"])            # pages that have fed the vocabulary since the last reset
            seedw = {w for sd in self.state["seeds"] for w in words(sd)}
            top2 = []
            for w in top:
                pend[w] = pend.get(w, 0) + 1
                if w in seedw or w.rstrip("'s") in seedw or len(w) < 4:
                    continue
                if n_acc >= 4 and pend[w] / n_acc > 0.6:
                    self.state["vocab"].pop(w, None); continue
                if pend[w] >= 2 or w in self.state["vocab"]:
                    top2.append(w)
            top = top2
        if not good:
            seed = self.seed_vocab()
            top = [w for w in top if w not in seed and w not in self.state["vocab"]]   # a rejected page never turns the topic's own words against it
        for w in top:
            tgt[w] = round(min(2.0, float(tgt.get(w, 0)) + 0.15 * weight), 3)
        if good:
            for w in top:
                self.state["negative"].pop(w, None)
        else:
            self.prune_negatives()
        self.save()
        return top

    # ------------------------------------------------------------------ fetching
    # one clock per domain for ALL projects: four projects used to hit Wikipedia four times as often as one, and got 429s
    _hits = {}
    _cool = {}
    _hits_lock = threading.Lock()

    class Cooling(Exception):
        pass

    @classmethod
    def cool_down(cls, url, seconds):
        d = domain_of(url)
        with cls._hits_lock:
            cls._cool[d] = max(cls._cool.get(d, 0), time.time() + seconds)

    @classmethod
    def cooling_until(cls, url):
        return cls._cool.get(domain_of(url), 0)

    def _polite(self, url):
        d = domain_of(url)
        until = Project._cool.get(d, 0)
        if until > time.time():
            raise Project.Cooling(f"{d} is cooling down until {time.strftime('%H:%M:%S', time.localtime(until))}")
        with Project._hits_lock:
            wait = self.state["delay"] - (time.time() - Project._hits.get(d, 0))
            Project._hits[d] = time.time() + max(0.0, wait)          # reserve the slot before sleeping
        if wait > 0:
            time.sleep(min(wait, 60))
        if "/w/api.php" in url or re.search(r"wikipedia\.org|wikimedia\.org|wikidata\.org", d):
            return                                            # Wikipedia articles are read through the MediaWiki API (meant for programs; the delay still applies)
        rp = self._robots.get(d)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser()
            try:
                # fetch robots.txt with our own User-Agent: the default urllib agent gets 403 from many sites, which
                # robotparser would read as "disallow everything"
                req = urllib.request.Request(f"https://{d}/robots.txt", headers=UA_BROWSER)
                with urllib.request.urlopen(req, timeout=15) as r:
                    rp.parse(r.read().decode("utf-8", errors="replace").splitlines())
            except urllib.error.HTTPError as e:
                rp = False if e.code in (401, 403) else None   # no robots.txt (404) → allowed
            except Exception:
                rp = None
            self._robots[d] = rp if rp is not None else "none"
        if rp == "none" or rp is None:
            return
        if rp and not rp.can_fetch("*", url):
            raise PermissionError("robots.txt disallows")

    def _api(self, q):
        """One MediaWiki API call under the shared limiter; a 429 cools the domain for every project."""
        url = f"https://en.wikipedia.org/w/api.php?{q}"
        self._polite(url)
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                retry = e.headers.get("Retry-After") if e.headers else None
                secs = int(retry) if (retry and str(retry).isdigit()) else 180
                Project.cool_down(url, secs)
                self.log(f"Wikipedia API throttled (HTTP {e.code}): pausing {secs // 60} min")
                raise Project.Cooling(f"wikipedia cooling {secs}s")
            raise

    # ------------------------------------------------------------------ arXiv (official export API; abstracts only)
    ARXIV_API = "https://export.arxiv.org/api/query"
    ARXIV_DELAY = 3          # arXiv asks for one request every 3 seconds

    def _arxiv_api(self, params):
        url = self.ARXIV_API + "?" + urllib.parse.urlencode(params)
        d = domain_of(url)
        until = Project._cool.get(d, 0)
        if until > time.time():
            raise Project.Cooling(f"{d} is cooling down until {time.strftime('%H:%M:%S', time.localtime(until))}")
        with Project._hits_lock:
            wait = self.ARXIV_DELAY - (time.time() - Project._hits.get(d, 0))
            Project._hits[d] = time.time() + max(0.0, wait)
        if wait > 0:
            time.sleep(min(wait, 60))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                Project.cool_down(url, 300); self.log("arXiv throttled: pausing 5 min")
                raise Project.Cooling("arxiv cooling 300s")
            raise

    @staticmethod
    def _arxiv_entries(xml_text):
        import xml.etree.ElementTree as ET
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return out
        for e in root.findall("a:entry", ns):
            aid = (e.findtext("a:id", "", ns) or "").strip()
            m = re.search(r"arxiv\.org/abs/([^v\s]+)(v\d+)?", aid)
            if not m:
                continue
            title = re.sub(r"\s+", " ", e.findtext("a:title", "", ns) or "").strip()
            summary = re.sub(r"\s+", " ", e.findtext("a:summary", "", ns) or "").strip()
            date = (e.findtext("a:published", "", ns) or "")[:10]
            authors = [re.sub(r"\s+", " ", a.findtext("a:name", "", ns) or "").strip() for a in e.findall("a:author", ns)]
            out.append({"id": m.group(1), "title": title, "summary": summary, "date": date, "authors": authors[:6]})
        return out

    def arxiv_search(self, query, n=10):
        """Candidates from arXiv for a seed phrase: title + abstract are the lead the gate judges."""
        xml_text = self._arxiv_api({"search_query": "all:" + " AND all:".join(words(query)[:4]) if words(query) else query,
                                    "start": 0, "max_results": n, "sortBy": "relevance"})
        out = []
        for e in self._arxiv_entries(xml_text):
            out.append({"url": f"https://arxiv.org/abs/{e['id']}", "title": e["title"], "why": e["summary"][:600], "from": f"search:arxiv:{query}"})
        return out

    def arxiv_fetch(self, url):
        """The abstract page's content through the API: title, authors, date, abstract (no HTML cleaning needed)."""
        m = re.search(r"arxiv\.org/abs/([^v\s?#]+)", url)
        if not m:
            raise ValueError("not an arXiv abstract address")
        entries = self._arxiv_entries(self._arxiv_api({"id_list": m.group(1), "max_results": 1}))
        if not entries:
            raise ValueError("arXiv: no such paper")
        e = entries[0]
        text = f"{e['title']}. {e['summary']}"
        if e["authors"]:
            text += f" (arXiv {e['id']}, {e['date']}; {', '.join(e['authors'])}{' et al.' if len(e['authors']) >= 6 else ''}.)"
        return e["title"], text, url

    def uses_arxiv(self):
        return any("arxiv.org" in d for d in self.state.get("domains", []))

    # ------------------------------------------------------------------ PubMed (NCBI E-utilities; abstracts only)
    EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    PUBMED_DELAY = 1.0       # NCBI allows 3 requests/s without a key; one per second keeps a wide margin

    def _eutils(self, tool, params):
        url = self.EUTILS + tool + ".fcgi?" + urllib.parse.urlencode({**params, "tool": "gramlab", "db": "pubmed"})
        d = domain_of(url)
        until = Project._cool.get(d, 0)
        if until > time.time():
            raise Project.Cooling(f"{d} is cooling down until {time.strftime('%H:%M:%S', time.localtime(until))}")
        with Project._hits_lock:
            wait = self.PUBMED_DELAY - (time.time() - Project._hits.get(d, 0))
            Project._hits[d] = time.time() + max(0.0, wait)
        if wait > 0:
            time.sleep(min(wait, 60))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                Project.cool_down(url, 300); self.log("PubMed throttled: pausing 5 min")
                raise Project.Cooling("pubmed cooling 300s")
            raise

    @staticmethod
    def _pubmed_articles(xml_text):
        import xml.etree.ElementTree as ET
        out = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return out
        for a in root.iter("PubmedArticle"):
            pmid = (a.findtext(".//PMID") or "").strip()
            title = re.sub(r"\s+", " ", "".join((a.find(".//ArticleTitle") is not None and a.find(".//ArticleTitle").itertext()) or "")).strip()
            parts = []
            for ab in a.findall(".//Abstract/AbstractText"):
                label = ab.get("Label")
                txt = re.sub(r"\s+", " ", "".join(ab.itertext())).strip()
                if txt:
                    parts.append((label.capitalize() + ": " if label and label.upper() != "UNLABELLED" else "") + txt)
            journal = (a.findtext(".//Journal/Title") or "").strip()
            year = (a.findtext(".//PubDate/Year") or a.findtext(".//PubDate/MedlineDate") or "")[:4]
            types = [t.text or "" for t in a.findall(".//PublicationType")]
            if pmid and title and parts:
                out.append({"pmid": pmid, "title": title.rstrip("."), "abstract": " ".join(parts), "journal": journal, "year": year, "review": any("Review" in t for t in types)})
        return out

    def pubmed_search(self, query, n=10):
        """Review articles first (closest to reference text), then anything, for a seed phrase."""
        ids = []
        for term in (f"({query}) AND review[pt] AND hasabstract AND english[la]", f"({query}) AND hasabstract AND english[la]"):
            try:
                data = json.loads(self._eutils("esearch", {"term": term, "retmax": n, "retmode": "json", "sort": "relevance"}))
                ids = data.get("esearchresult", {}).get("idlist", [])
            except (json.JSONDecodeError, KeyError):
                ids = []
            if ids:
                break
        if not ids:
            return []
        out = []
        for art in self._pubmed_articles(self._eutils("efetch", {"id": ",".join(ids), "retmode": "xml"})):
            out.append({"url": f"https://pubmed.ncbi.nlm.nih.gov/{art['pmid']}/", "title": art["title"], "why": art["abstract"][:600], "from": f"search:pubmed:{query}"})
        return out

    def pubmed_fetch(self, url):
        m = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url)
        if not m:
            raise ValueError("not a PubMed address")
        arts = self._pubmed_articles(self._eutils("efetch", {"id": m.group(1), "retmode": "xml"}))
        if not arts:
            raise ValueError("PubMed: no abstract for this record")
        a = arts[0]
        text = f"{a['title']}. {a['abstract']} ({'Review, ' if a['review'] else ''}{a['journal']}{', ' + a['year'] if a['year'] else ''}; PubMed {a['pmid']}.)"
        return a["title"], text, url

    def uses_pubmed(self):
        return any("pubmed.ncbi.nlm.nih.gov" in d for d in self.state.get("domains", []))

    def wiki_search(self, query, n=8):
        q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json"})
        data = self._api(q)
        out = []
        for r in data.get("query", {}).get("search", []):
            t = r["title"]
            out.append({"url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_")), "title": t,
                        "why": re.sub(r"<[^>]+>", "", r.get("snippet", "")), "from": f"search:{query}"})
        return out

    def wiki_links(self, title, n=60):
        """Outgoing article links and external references of a Wikipedia article."""
        out = []
        q = urllib.parse.urlencode({"action": "query", "prop": "links|extlinks", "pllimit": n, "ellimit": n, "plnamespace": 0, "titles": title, "format": "json"})
        data = self._api(q)
        for page in data.get("query", {}).get("pages", {}).values():
            for l in page.get("links", []):
                out.append({"url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(l["title"].replace(" ", "_")), "title": l["title"], "why": "", "from": f"links:{title}"})
            for e in page.get("extlinks", []):
                u = e.get("*") or e.get("url") or ""
                if u.startswith("http") and allowed(u, self.state["domains"]):
                    out.append({"url": u, "title": domain_of(u) + " " + u.rsplit("/", 1)[-1][:60], "why": "", "from": f"refs:{title}"})
        return out

    def wiki_category_members(self, title, max_cats=2, n=50):
        """The accepted article's categories whose names fit the topic, and their member articles: a structured
        source of on-topic pages ('Category:Dietary minerals', 'Category:Large language models'), used when link
        harvesting runs dry. Hidden/maintenance categories are skipped; each category is expanded once per project."""
        done = set(self.state.get("categories_done", []))
        q = urllib.parse.urlencode({"action": "query", "prop": "categories", "clshow": "!hidden", "cllimit": 30, "titles": title, "format": "json"})
        data = self._api(q)
        cats = []
        for page in data.get("query", {}).get("pages", {}).values():
            for c in page.get("categories", []):
                name = c["title"].split(":", 1)[-1]
                if name in done or re.search(r"\b(?:births|deaths|stubs|articles|pages|wikipedia|cs1|use \w+ dates|alumni|people|establishments|disestablishments)\b", name, re.I):
                    continue
                g = self.gate_text(name, title=None)
                if g["score"] > 0 or self.title_ok(name):
                    cats.append((g["score"], name))
        cats.sort(reverse=True)
        out = []
        for sc, name in cats[:max_cats]:
            q = urllib.parse.urlencode({"action": "query", "list": "categorymembers", "cmtitle": "Category:" + name, "cmnamespace": 0, "cmlimit": n, "format": "json"})
            try:
                d2 = self._api(q)
            except Project.Cooling:
                break
            except Exception:
                continue
            for m in d2.get("query", {}).get("categorymembers", []):
                out.append({"url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(m["title"].replace(" ", "_")), "title": m["title"], "why": name, "from": f"category:{name}"})
            done.add(name)
        self.state["categories_done"] = sorted(done)[-400:]
        if out:
            self.log(f"  +{len(out)} candidates from categories: {', '.join(n for _, n in cats[:max_cats])}")
        return out

    def fetch(self, url):
        from .library import fetch_url
        import shutil
        if "arxiv.org/abs/" in url:
            return self.arxiv_fetch(url)
        if "pubmed.ncbi.nlm.nih.gov/" in url:
            return self.pubmed_fetch(url)
        if url.lower().split("?")[0].endswith(".pdf") and not shutil.which("pdftotext"):
            raise ValueError("PDF skipped: pdftotext (poppler) is not installed on this machine")   # no fetch, no delay
        self._polite(url)
        return fetch_url(url)

    # ------------------------------------------------------------------ records
    def record(self, title, text, url, license=""):
        url = canonical_url(url)
        d = domain_of(url)
        paper = "arxiv.org" in d or "pubmed.ncbi" in d
        tier = 2 if ("wikipedia.org" in d or paper) else (1 if TIER1.search(d) else 3)
        rec = {"title": title, "text": text, "source": url, "publisher": d, "date": time.strftime("%Y-%m-%d"), "type": "paper" if paper else ("reference" if tier == 2 else ("statistics" if tier == 1 else "web")),
               "domain": "general", "tier": tier, "license": "arXiv abstract (free to redistribute)" if "arxiv.org" in d else ("PubMed abstract (NLM terms)" if "pubmed.ncbi" in d else ("CC BY-SA 4.0" if tier == 2 else ("public domain" if ".gov" in d else "unknown"))), "language": "en", "project": self.name}
        if license:
            rec["license"] = license; rec["tier"] = 2; rec["type"] = "reference"
        self.mod_dir.mkdir(parents=True, exist_ok=True)
        with open(self.mod_dir / f"{self.name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not (self.mod_dir / "module.json").exists():
            json.dump({"name": self.name, "domain": "general", "tier": 2, "weight": 1.2, "language": "en", "chunk_words": 100, "date": time.strftime("%Y-%m"),
                       "notes": f"project collector '{self.name}': seeds {self.state['seeds']}", "enabled": True}, open(self.mod_dir / "module.json", "w", encoding="utf-8"), indent=1)
        return rec

    def records(self):
        p = self.mod_dir / f"{self.name}.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    def confirm(self, source_key, url):
        """Add a confirming address to an existing record's `also` list (support without duplication)."""
        recs = self.records()
        for r in recs:
            if r.get("source") == source_key:
                also = r.setdefault("also", [])
                if url not in also and url != r["source"]:
                    also.append(url)
        p = self.mod_dir / f"{self.name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def build(self):
        from . import modules as mod
        try:
            if not any(m.get("name") == self.name for m in mod.load_registry(self.d).values()):
                mod.scan(self.d, str(self.mod_dir))
            return mod.build(self.d, self.name)
        except Exception as e:
            self.log(f"build failed: {e}")
            return None

    # ------------------------------------------------------------------ one step
    SEEDS_PER_SEARCH = 10

    def seed_frontier(self):
        """Search a slice of the seed list (10 per call, rotating through the list across calls). Every search takes
        a 10 s slot of the shared Wikipedia clock while the runner lock is held, so a 50-seed project searched in one
        go stalled every other project for eight minutes."""
        n = 0
        seeds = list(self.state["seeds"])
        start = int(self.state.get("seed_cursor", 0)) % max(1, len(seeds))
        batch = (seeds + seeds)[start:start + self.SEEDS_PER_SEARCH] if len(seeds) > self.SEEDS_PER_SEARCH else seeds
        self.state["seed_cursor"] = (start + len(batch)) % max(1, len(seeds))
        for s in batch:
            for label, on, fn in (("arXiv", self.uses_arxiv(), self.arxiv_search), ("PubMed", self.uses_pubmed(), self.pubmed_search)):
                if not on:
                    continue
                try:
                    n += self.push(fn(s))
                except Project.Cooling as e:
                    self.log(f"search paused: {e}")
                except Exception as e:
                    self.log(f"{label} search '{s}' failed: {str(e)[:60]}")
            try:
                n += self.push(self.wiki_search(s))
            except Project.Cooling as e:
                self.log(f"search paused: {e}"); break
            except Exception as e:
                if "getaddrinfo" in str(e) or "timed out" in str(e):
                    Project.cool_down("https://en.wikipedia.org/", 60)
                    self.log("offline? searches paused 1 min"); return -1          # not 'no candidates': try again soon
                self.log(f"search '{s}' failed: {e}")
        self.log(f"seeded frontier: {n} candidates from {len(batch)} of {len(seeds)} seeds")
        self.state["last_search"] = time.time()
        if n:
            self.state["backoff"] = 60; self.state["sleep_until"] = 0
        self.save()
        return n

    # ------------------------------------------------------------------ list mode: a fixed reading list, in full
    COMBOS_PER_TURN = 10         # wider searches per turn when a topic has run out of candidates
    PER_TURN = 8                 # articles per turn; other projects take theirs in between
    BUILD_AT = (40, 150, 400, 700)

    def list_path(self):
        return self.dir / "list.jsonl"

    def reading_list(self):
        if not self.list_path().exists():
            return []
        with open(self.list_path(), encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def add_titles(self, titles, why=""):
        """Put article titles on the reading list (each once). The text is fetched whole; there is no topic gate."""
        have = {r["title"].lower() for r in self.reading_list()}
        new = [t for t in dict.fromkeys(t.strip() for t in titles) if t and t.lower() not in have]
        if new:
            with open(self.list_path(), "a", encoding="utf-8") as f:
                for t in new:
                    f.write(json.dumps({"title": t, "why": why}, ensure_ascii=False) + "\n")
        return len(new)

    NOT_ARTICLES = re.compile(r"^(?:Outline|Index|List|Lists|Glossary|Timeline) of\b|\(list\)|\(journal\)|\bJournal\b|\(disambiguation\)")

    def on_other_lists(self):
        """Titles that another reading list already holds in full."""
        out = set()
        for f in self.dir.parent.glob("*/list.jsonl"):
            if f.parent != self.dir:
                with open(f, encoding="utf-8") as h:
                    out |= {json.loads(l)["title"].lower() for l in h if l.strip()}
        return out

    def load_list_page(self, page):
        """Article titles linked from a Wikipedia list page (e.g. 'Wikipedia:Vital articles/Level 3')."""
        out, cont = [], {}
        for _ in range(30):
            data = self._api(urllib.parse.urlencode({"action": "query", "format": "json", "redirects": 1, "prop": "links", "plnamespace": 0, "pllimit": "max", "titles": page, **cont}))
            for pg in data.get("query", {}).get("pages", {}).values():
                out += [x["title"] for x in pg.get("links", [])]
            cont = data.get("continue") or {}
            if not cont:
                break
        return out

    def add_book(self, url, license="", only=""):
        """An open textbook by its address: its chapter pages join the reading list (`only`: a pattern the chapter
        address must match). The licence is the one checked by hand; it is stored with every page."""
        books = self.state.setdefault("books", [])
        if not any(b["url"] == url for b in books):
            books.append({"url": url, "license": license, "only": only, "loaded": False})

    def load_book(self, b):
        self._polite(b["url"])
        with urllib.request.urlopen(urllib.request.Request(b["url"], headers=UA), timeout=40) as r:
            page = r.read(8_000_000).decode("utf-8", errors="replace")
        base = b["url"].rstrip("/") + "/"
        links = []
        for h in re.findall(r'href=["\']([^"\'#?]+)', page):
            u = urllib.parse.urljoin(base, h)
            if u.startswith(base) and "/chapter/" in u and (not b.get("only") or re.search(b["only"], u)) and u not in links:
                links.append(u)
        have = {r.get("url") for r in self.reading_list()}
        with open(self.list_path(), "a", encoding="utf-8") as f:
            for u in links:
                if u not in have:
                    f.write(json.dumps({"title": u, "url": u, "license": b.get("license", ""), "why": base}, ensure_ascii=False) + "\n")
        return len(links)

    def step_board(self):
        """the list that writes itself: articles somebody needed (workboard.py)"""
        from . import workboard as wb
        board = wb.Board(self.d); got, took = wb.collect(board, self); a, built = self.state["accepted"], self.state.get("built_at", 0)
        if a > built and (a - built >= 60 or a - built >= 5 and time.time() - self.state.get("built_when", 0) > 3600 or not took):
            self.build(); self.built = True; self.state["built_at"] = a; self.state["built_when"] = time.time(); self.log(f"index rebuilt: {a} articles that were asked for")
        if got:
            self.log(f"stored {got} articles that were asked for ({a} in total)"); board.log("collector", f"stored {got} articles, {a} in total")
        self.save(); return {"list": True, "stored": got, "left": None}

    def step_list(self):
        if self.state.get("board"):
            return self.step_board()
        for b in self.state.get("books", []):
            if not b.get("loaded") and b.get("tries", 0) < 3:
                try:
                    n = self.load_book(b); b["loaded"] = True; self.log(f"textbook {b['url'][:60]}: {n} chapters on the list")
                except Project.Cooling:
                    pass
                except Exception as e:
                    b["tries"] = b.get("tries", 0) + 1; self.log(f"textbook {b['url'][:60]} not loaded: {str(e)[:70]}")
                self.save()
        page = self.state.get("list_page")
        if page and not self.state.get("list_loaded"):
            try:
                pages, n = [page] if isinstance(page, str) else list(page), 0
                other = self.on_other_lists() if len(pages) > 1 else set()
                for one in pages:                                             # in this order: the first list is read first
                    n += self.add_titles([t for t in self.load_list_page(one) if t.lower() not in other and not self.NOT_ARTICLES.search(t)], why=one)
            except Exception as e:
                self.log(f"reading list not loaded yet: {str(e)[:80]}"); self.state["sleep_until"] = time.time() + 60; self.save()
                return {"waiting": True}
            self.state["list_loaded"] = True; self.log(f"reading list loaded: {n} titles from {page if isinstance(page, str) else f'{len(page)} lists'}"); self.save()
        done, failed = set(self.state.get("list_done", [])), self.state.setdefault("list_failed", {})
        todo = [r for r in self.reading_list() if r["title"].lower() not in done and failed.get(r["title"], 0) < 3]
        todo.sort(key=lambda r: 0 if r.get("url") else 1)                    # the few textbook chapters first
        got = 0
        for item in todo[: self.PER_TURN]:
            title = item["title"]
            url = item.get("url") or "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            try:
                real, text, src = self.fetch(url)
            except Project.Cooling:
                break
            except Exception as e:
                msg = str(e)
                if any(k in msg for k in ("getaddrinfo", "timed out", "refused", "reset", "unreachable", "Temporary failure", "EOF occurred", "RemoteDisconnected", "429", "503")):
                    Project.cool_down(url, 120 if "429" in msg or "503" in msg else 60); self.log(f"paused, nothing lost: {msg[:60]}"); break
                failed[title] = failed.get(title, 0) + 1; self.log(f"skip {title[:50]}: {msg[:60]}"); continue
            self.state["fetched"] += 1
            if item.get("url") or real.lower() not in done:    # two list entries can lead to one article
                self.record(real, text, src, license=item.get("license", "")); self.state["accepted"] += 1; got += 1
            done |= {title.lower()} if item.get("url") else {title.lower(), real.lower()}
        self.state["list_done"] = sorted(done)
        a, built = self.state["accepted"], self.state.get("built_at", 0)
        left = len(todo) - got
        if a > built and (any(built < b <= a for b in self.BUILD_AT) or a - built >= 300 or left <= 0):
            self.build(); self.built = True; self.state["built_at"] = a; self.log(f"index rebuilt: {a} full articles searchable")
        if got:
            self.log(f"stored {got} full articles ({a} in total, {max(0, left)} to go)")
        self.save()
        return {"list": True, "stored": got, "left": left}

    def step(self):
        """Fetch one candidate, judge it, store or discard, expand. Returns a dict describing what happened."""
        if self.state.get("mode") == "list":
            return self.step_list()
        if self.state["accepted"] >= self.state["max_pages"]:
            self.state["enabled"] = False; self.log("max_pages reached; switched off"); self.save()
            return {"done": True}
        it = self.pop()
        if it is not None and it.get("score", 0) < self.state["threshold"] / 3 and time.time() - self.state.get("last_search", 0) > 1800:
            # the queue holds only weak candidates: search again (seeds + learned terms); if that finds nothing, go on
            # with the queue anyway — never stall on a full queue
            self.state["last_search"] = time.time()
            self.log("queue is weak: searching again (seeds, then seeds × top learned terms)"); self.save()
            n = self.seed_frontier()
            terms = sorted(self.state["vocab"].items(), key=lambda kv: -kv[1])[:2]
            try:
                # seed × learned-term searches only when the seeds themselves found nothing (they rarely add
                # candidates and cost 80 s under the runner lock)
                for sd in (self.state["seeds"][:4] if n == 0 else []):
                    for w, _ in terms:
                        try:
                            n += self.push(self.wiki_search(f"{sd} {w}", 5))
                        except Project.Cooling:
                            raise
                        except Exception:
                            pass
            except Project.Cooling:
                pass
            if n:
                self.push([it]); it = self.pop()
        if it is None:
            if time.time() < self.state.get("sleep_until", 0):
                return {"waiting": True}
            n_seeded = self.seed_frontier()
            if n_seeded == 0:
                try:
                    recent = [r for r in self.records()][-6:] if hasattr(self, "records") else []
                    for r in recent:                                    # categories of recent accepted pages
                        n_seeded += self.push(self.wiki_category_members(str(r.get("title", ""))))
                except Exception:
                    pass
            if n_seeded < 0:                                   # offline: short pause, no backoff growth
                self.state["sleep_until"] = time.time() + 60; self.save()
                return {"waiting": True, "offline": True}
            if n_seeded == 0:
                # nothing found (or the search refused): wait before asking again instead of hammering
                self.state["backoff"] = min(3600, max(60, int(self.state.get("backoff", 60)) * 2))
                self.state["sleep_until"] = time.time() + self.state["backoff"]
                self.log(f"no candidates; waiting {self.state['backoff'] // 60} min before searching again"); self.save()
                # expand by learned terms: the heaviest learned words combined with each seed
                # (a few per turn, continuing where the last turn stopped: 50 seeds × 6 words at once held the other
                # projects up for 23 minutes)
                terms = sorted(self.state["vocab"].items(), key=lambda kv: -kv[1])[:6]
                combos = [f"{s} {w}" for s in self.state["seeds"] for w, _ in terms]
                at, t0, found = int(self.state.get("combo_at", 0)), time.time(), 0
                for q in range(min(self.COMBOS_PER_TURN, len(combos))):
                    if time.time() - t0 > 60:
                        break
                    try:
                        found += self.push(self.wiki_search(combos[at % len(combos)], 5)) or 0
                    except Project.Cooling:
                        break
                    except Exception:
                        pass
                    at += 1
                self.state["combo_at"] = at % max(1, len(combos))
                if found:                                  # something to read: no reason to keep waiting
                    self.state["sleep_until"] = 0; self.state["backoff"] = 60
                    self.log(f"wider search: {found} new candidates")
                self.save()
            return {"seeded": True}
        url = it["url"]
        if Project.cooling_until(url) > time.time():
            self.push([it]); return {"waiting": True, "cooling": domain_of(url)}
        try:
            title, text, src = self.fetch(url)
        except Project.Cooling as e:
            self.push([it])                                            # nothing lost: back in the queue
            self.state["sleep_until"] = Project.cooling_until(url)
            return {"url": url, "cooling": str(e)}
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ("getaddrinfo failed", "Name or service not known", "timed out", "Connection refused", "Connection reset", "Network is unreachable", "Temporary failure", "EOF occurred", "RemoteDisconnected")):
                if online():
                    # the connection works, so it is this address: three tries, then let it go (a site that no longer
                    # exists stood first in the queue and was retried for hours)
                    it = dict(it, net_tries=int(it.get("net_tries", 0)) + 1)
                    if it["net_tries"] >= 3:
                        self.mark_visited(url, "gone: site not reachable", it.get("score", 0), it.get("title", ""))
                        self.log(f"skip {url[:70]}: site not reachable (3 tries)"); self.save()
                        return {"url": url, "gone": True}
                    Project.cool_down(url, 60); self.push_back(it)
                    self.log(f"{domain_of(url)} does not answer (try {it['net_tries']} of 3)"); self.save()
                    return {"url": url, "unreachable": True}
                # the laptop's connection, not the page: keep the page, rest the domain a minute, count nothing
                Project.cool_down(url, 60)
                self.push([it]); self.state["sleep_until"] = time.time() + 60
                if "offline" not in (self.state["log"][-1] if self.state["log"] else ""):   # the newest line, not the oldest
                    self.log(f"offline? ({msg[:60]}) — pausing 1 min, page kept"); self.save()
                return {"url": url, "offline": True}
            if "429" in msg or "Too Many Requests" in msg or "503" in msg:
                # throttled: keep the page, rest this domain (Retry-After when given, else 2 min, doubling to 20 min)
                retry = getattr(getattr(e, "headers", None), "get", lambda k, dflt=None: dflt)("Retry-After", None)
                n = self.state.get("throttles", 0) + 1; self.state["throttles"] = n
                secs = int(retry) if (retry and str(retry).isdigit()) else min(1200, 120 * (2 ** min(n - 1, 4)))
                Project.cool_down(url, secs)
                self.push([it]); self.state["sleep_until"] = time.time() + secs
                self.log(f"throttled by {domain_of(url)} (HTTP 429): pausing that domain {secs // 60} min, page kept")
                self.save()
                return {"url": url, "throttled": secs}
            self.mark_visited(url, f"error: {e}", it.get("score", 0), it.get("title", ""))
            self.log(f"skip {url[:70]}: {e}")
            self.save()
            return {"url": url, "error": str(e)}
        self.state["fetched"] += 1
        self.state["throttles"] = 0
        # a paper's title rarely carries the topic word ("Attention Is All You Need" does, "LLaMA" does not): the
        # abstract is the judge for arXiv, the title rule stays for encyclopedia pages
        g = self.gate_text(title + " " + text[:4000], title=None if ("arxiv.org" in url or "pubmed.ncbi" in url) else title)
        if g["score"] >= self.state["threshold"]:
            # duplicates: the same text reached by another address, a mirror, or a page that only repeats what is
            # already stored is kept as a *confirmation* of the record it overlaps, never as a second record —
            # otherwise "agreed across sources" would count copies
            dd = Dedup(self.records())
            nov = dd.novelty(text)
            if nov < 0.3:
                k, t, j = dd.closest(text)
                self.confirm(k, src)
                self.mark_visited(url, f"duplicate of {t} ({int((1 - nov) * 100)}% already stored)", g["score"], title)
                self.log(f"duplicate ({int((1 - nov) * 100)}% known) {title[:50]} → confirms {t[:40]}")
                self.save()
                return {"url": url, "title": title, "score": g["score"], "duplicate_of": t, "novelty": nov}
            self.record(title, text, src)
            self.state["accepted"] += 1
            self.learn_from(text, True)
            self.mark_visited(url, "accepted", g["score"], title)
            self.log(f"accepted ({g['score']}) {title[:60]}")
            if "/wiki/" in url:
                try:
                    n = self.push(self.wiki_links(title))
                    self.log(f"  +{n} candidates from its links/references")
                    if n < 5 or len(self.frontier()) < 40:        # links ran dry: the page's categories feed the queue
                        try:
                            self.push(self.wiki_category_members(title))
                        except Project.Cooling:
                            pass
                        except Exception as e:
                            self.log(f"  categories failed: {e}")
                except Exception as e:
                    self.log(f"  links failed: {e}")
            if self.state["accepted"] % 5 == 0:
                self.build()
        else:
            self.state["rejected"] += 1
            self.learn_from(text, False, 0.3)
            self.mark_visited(url, "rejected", g["score"], title)
            self.log(f"rejected ({g['score']}) {title[:60]}")
        self.save()
        return {"url": url, "title": title, "score": g["score"], "hits": g["hits"][:6], "accepted": g["score"] >= self.state["threshold"]}

    def ingest(self, title: str, text: str, url: str, expand: bool = True):
        """A page you added by hand is a labelled example: it is kept as a project record, teaches the vocabulary with
        full weight, and (for Wikipedia pages) its links and references join the queue — the same path as an accepted
        page, without the gate, because you are the gate here."""
        url = canonical_url(url)
        recs = self.records()
        if any(r.get("source") == url for r in recs):
            return {"already": True}
        dd = Dedup(recs)
        if recs and dd.novelty(text) < 0.3:
            k, t, j = dd.closest(text)
            self.confirm(k, url)
            self.log(f"added by hand but {int((1 - dd.novelty(text)) * 100)}% already stored as '{t[:40]}' — kept as confirmation")
            self.save()
            return {"duplicate_of": t, "novelty": dd.novelty(text)}
        self.record(title, text, url)
        recs = self.records(); recs[-1]["by_hand"] = True
        with open(self.mod_dir / f"{self.name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.state["accepted"] += 1
        top = self.learn_from(text, True, 2.0)
        self.mark_visited(url, "added by hand", 1.0, title)
        n = 0
        if expand and "/wiki/" in url:
            try:
                n = self.push(self.wiki_links(title))
            except Exception as e:
                self.log(f"links failed: {e}")
        self.log(f"added by hand: {title[:60]} (+{n} candidates)")
        self.save()
        self.build()
        return {"learned": top[:10], "candidates": n}

    def rejudge(self):
        """Re-score every stored record with the current gate; records below the threshold move to
        <project>/demoted.jsonl (kept, not indexed) and the shard is rebuilt. Used after a gate change."""
        recs = self.records()
        dem_path = self.dir / "demoted.jsonl"
        demoted_old = [json.loads(l) for l in open(dem_path, encoding="utf-8") if l.strip()] if dem_path.exists() else []
        seen, pool = set(), []
        for r in recs + demoted_old:                              # demoted pages are judged again too: a rule change can bring them back
            if r.get("source") in seen:
                continue
            seen.add(r.get("source")); pool.append({k: v for k, v in r.items() if k not in ("demoted_score", "demoted")})
        self.prune_negatives()
        keep, drop = [], []
        for r in pool:
            sc = self.gate_text(r.get("title", "") + " " + r.get("text", "")[:4000], title=r.get("title", ""))["score"]
            (keep if sc >= self.state["threshold"] or r.get("by_hand") else drop).append((sc, r))
        p = self.mod_dir / f"{self.name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for _, r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(dem_path, "w", encoding="utf-8") as f:
            for sc, r in drop:
                f.write(json.dumps({**r, "demoted_score": sc, "demoted": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")
        self.state["accepted"] = len(keep)
        self.log(f"re-judged {len(pool)} pages with the current gate: kept {len(keep)}, demoted {len(drop)}")
        self.save()
        self.build()
        return {"kept": len(keep), "demoted": [r["title"] for _, r in drop]}

    def feedback(self, url: str, good: bool):
        """👍 / 👎 on a found page: re-learn from its stored text with full weight (👎 also removes the record)."""
        recs = []
        p = self.mod_dir / f"{self.name}.jsonl"
        if p.exists():
            recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        hit = next((r for r in recs if r["source"] == url), None)
        if hit:
            self.learn_from(hit["text"], good, 2.0)
            if not good:
                recs = [r for r in recs if r["source"] != url]
                with open(p, "w", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                self.state["accepted"] = max(0, self.state["accepted"] - 1)
                self.build()
        self.log(f"{'👍' if good else '👎'} {url[:70]}")
        self.save()
        return bool(hit)

    def status(self):
        fr = self.frontier(); done = set(self.state.get("list_done", []))
        recs = []
        p = self.mod_dir / f"{self.name}.jsonl"
        if p.exists():
            from collections import deque                                           # only the newest: reading the whole file made the list take 20 to 30 seconds
            with open(p, encoding="utf-8") as f: recs = [json.loads(l) for l in deque(f, maxlen=30) if l.strip()]
        vocab = sorted(self.state["vocab"].items(), key=lambda kv: -kv[1])[:25]
        return {"name": self.name, "seeds": self.state["seeds"], "exclude": self.state.get("exclude", []), "must": self.state.get("must", []), "topic_words": self.state.get("topic_words", []), "enabled": self.state["enabled"], "threshold": self.state["threshold"], "delay": self.state["delay"],
                "accepted": self.state["accepted"], "rejected": self.state["rejected"], "fetched": self.state["fetched"], "mode": self.state.get("mode", "topic"),
                "frontier": len(fr) if self.state.get("mode") != "list" else max(0, sum(1 for r in self.reading_list() if r["title"].lower() not in done)),
                "next": [{"title": f.get("title"), "score": f.get("score"), "url": f["url"]} for f in sorted(fr, key=lambda x: -x.get("score", 0))[:8]],
                "pages": [{"title": r["title"], "url": r["source"], "tier": r["tier"], "words": len(r["text"].split()), "date": r["date"]} for r in recs[-30:]][::-1],
                "learned_terms": vocab, "negative_terms": sorted(self.state["negative"].items(), key=lambda kv: -kv[1])[:12], "log": self.state["log"][-25:][::-1],
                "domains": self.state["domains"], "last": self.state["last"]}


# ---------------------------------------------------------------------- registry + background runner
def list_projects(d: Path):
    root = Path(d) / "projects"
    if not root.exists():
        return []
    return [Project(d, p.name).status() for p in sorted(root.iterdir()) if (p / "project.json").exists()]


class Runner:
    """One background thread per app; runs enabled projects round-robin, one step at a time."""

    def __init__(self, d: Path, on_built=None, busy=None):
        self.d, self.on_built = Path(d), on_built
        self.thread, self.stop = None, False
        self.lock = threading.Lock()
        self.busy = busy            # callable → True while the app is (re)mounting shards: the collector waits then
        self.last_backup = 0.0      # automatic snapshot at start and every 6 hours while anything is collecting
        self._requeued = set()      # projects whose transient failures were re-queued at this start
        self.backup_every = 6 * 3600

    def _wait_idle(self):
        while not self.stop and self.busy and self.busy():
            time.sleep(1)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stop:
            ran = False
            try:
                projects = list_projects(self.d)
            except Exception as e:          # one bad project file must not stop the collector for all of them
                print(f"[runner] list_projects failed: {e}", flush=True); time.sleep(10); continue
            if any(st["enabled"] for st in projects) and time.time() - self.last_backup > self.backup_every:
                self.last_backup = time.time()
                try:
                    from .backup import create as _snapshot
                    r = _snapshot(self.d, label="auto"); print(f"[runner] snapshot {r['name']} ({r['zipped'] // 1024} KB)", flush=True)
                except Exception as e:
                    print(f"[runner] snapshot failed: {e}", flush=True)
            asked = [p for p in projects if p["enabled"] and p["name"] == "asked-for"]      # what somebody needs has a turn after every other list
            for st in [x for p in projects if p["enabled"] and p["name"] != "asked-for" for x in (asked + [p])] or asked:
                try:
                    pr = Project(self.d, st["name"])
                except Exception as e:
                    print(f"[runner] {st.get('name')}: cannot open ({e})", flush=True); continue
                if st["name"] not in self._requeued:
                    self._requeued.add(st["name"])
                    try:
                        if pr.state.get("mode") != "list":
                            pr.requeue_errors()
                    except Exception as e:
                        print(f"[runner] {pr.name}: requeue failed ({e})", flush=True)
                before = pr.state["accepted"] // 5; is_list = pr.state.get("mode") == "list"
                self._wait_idle()
                if self.stop:
                    break
                try:
                    t0 = time.time()
                    with self.lock:
                        pr.step()
                    if time.time() - t0 > 90:
                        pr.log(f"slow step: {int(time.time() - t0)} s"); pr.save()
                except Exception as e:
                    try:
                        pr.log(f"step failed: {e}"); pr.save()
                    except Exception as e2:                 # never let a save failure kill the collector thread
                        print(f"[runner] {pr.name}: save failed ({e2})", flush=True)
                if (getattr(pr, "built", False) if is_list else pr.state["accepted"] // 5 != before) and self.on_built:
                    try:
                        self.on_built()
                    except Exception:
                        pass
                ran = True
            time.sleep(2 if ran else 10)


# ---------------------------------------------------------------------- duplicates
def shingles(text: str, k: int = 6):
    ws = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(ws[i:i + k])) for i in range(max(0, len(ws) - k + 1))}


def canonical_url(url: str) -> str:
    """One address per page: scheme/host case, www. and m./mobile. prefixes, AMP suffixes, tracking parameters,
    fragments and trailing slashes removed."""
    u = urllib.parse.urlsplit(url.strip())
    host = u.netloc.lower()
    host = re.sub(r"^(?:www\d?|m|mobile|amp)\.", "", host)
    path = re.sub(r"/(?:amp|index\.html?)$", "", u.path.rstrip("/")) or "/"
    keep = [(k, v) for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=False)
            if not re.match(r"^(?:utm_|fbclid|gclid|ref$|ref_|source$|mc_|_ga|yclid|igshid)", k, re.I)]
    return urllib.parse.urlunsplit((u.scheme or "https", host, path, urllib.parse.urlencode(sorted(keep)), ""))


class Dedup:
    """Near-duplicate detection for a set of records: 6-word shingles per record; `novelty(text)` is the share of a
    text's shingles not already stored, `closest(text)` the stored record it overlaps most."""

    def __init__(self, records):
        self.sets = {r.get("source", r.get("title", "")): shingles(r.get("text", "")) for r in records}
        self.titles = {r.get("source", r.get("title", "")): r.get("title", "") for r in records}
        self.all = set().union(*self.sets.values()) if self.sets else set()

    def novelty(self, text: str) -> float:
        sh = shingles(text)
        if not sh:
            return 0.0
        return round(len(sh - self.all) / len(sh), 3)

    def closest(self, text: str):
        sh = shingles(text)
        best, bk = 0.0, None
        for k, st in self.sets.items():
            if not st:
                continue
            j = len(sh & st) / max(1, len(sh | st))
            if j > best:
                best, bk = j, k
        return (bk, self.titles.get(bk, ""), round(best, 3)) if bk else (None, "", 0.0)
