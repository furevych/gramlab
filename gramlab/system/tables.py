"""Answers read straight from the data tables (Data tab): one exact number with its year and source instead of a sentence
that merely mentions the topic. Deliberately strict: a question is taken only when EVERY word of it is understood
(what is asked, about whom, when); anything else ("why was inflation high …") goes on to the articles.
Nothing is estimated: when the asked year is missing, the nearest year in the table is given and named as such."""
import re, sqlite3
from pathlib import Path

NAMES = {"usa": "United States", "us": "United States", "u.s.": "United States", "america": "United States", "the states": "United States", "uk": "United Kingdom", "britain": "United Kingdom", "great britain": "United Kingdom", "england": None,
         "russia": "Russian Federation", "south korea": "Korea, Rep.", "korea": "Korea, Rep.", "north korea": "Korea, Dem. People's Rep.", "turkey": "Turkiye", "egypt": "Egypt, Arab Rep.", "iran": "Iran, Islamic Rep.", "venezuela": "Venezuela, RB",
         "vietnam": "Viet Nam", "syria": "Syrian Arab Republic", "slovakia": "Slovak Republic", "czech republic": "Czechia", "hong kong": "Hong Kong SAR, China", "macau": "Macao SAR, China", "laos": "Lao PDR", "kyrgyzstan": "Kyrgyz Republic", "yemen": "Yemen, Rep.",
         "gambia": "Gambia, The", "bahamas": "Bahamas, The", "ivory coast": "Cote d'Ivoire", "dr congo": "Congo, Dem. Rep.", "congo": "Congo, Rep.", "palestine": "West Bank and Gaza", "puerto rico": "Puerto Rico (US)", "swaziland": "Eswatini", "burma": "Myanmar",
         "macedonia": "North Macedonia", "cape verde": "Cabo Verde", "micronesia": "Micronesia, Fed. Sts.", "somalia": "Somalia, Fed. Rep.", "eu": "European Union", "the world": "World", "eurozone": "Euro area"}
# what is asked → the indicator's label in the table, a unit, and how to write the number
IND = [(r"gdp per (?:capita|person|head)(?: ppp| at ppp)|ppp gdp per (?:capita|person)", "GDP per person, PPP (int. $)", "international dollars per person"), (r"gdp per (?:capita|person|head)|per capita gdp", "GDP per person (US$)", "$"),
       (r"(?:real )?(?:gdp|economic) growth(?: rate)?|growth of (?:the )?(?:gdp|economy)", "GDP growth (%)", "%"), (r"gdp|gross domestic product|size of the economy|(?:(?<=big is the )|(?<=large is the ))economy", "GDP (US$)", "$"), (r"(?:annual )?(?:cpi )?inflation(?: rate)?|consumer price inflation", "Inflation (%)", "%"),
       (r"youth unemployment.*", None, ""), (r"unemployment(?: rate)?|jobless rate", "Unemployment (%)", "%"), (r"exports?(?: share)?(?: of gdp| to gdp)?", "Exports (% of GDP)", "% of GDP"), (r"imports?(?: share)?(?: of gdp| to gdp)?", "Imports (% of GDP)", "% of GDP"),
       (r"(?:central )?government debt(?: to gdp| of gdp)?|public debt(?: to gdp)?|debt to gdp(?: ratio)?", "Central government debt (% of GDP)", "% of GDP"), (r"lending (?:interest )?rate", "Lending interest rate (%)", "%"),
       (r"gini(?: index| coefficient)?|(?:income )?inequality(?: index)?", "Inequality (Gini index)", ""), (r"(?:foreign direct investment|fdi)(?: inflows?)?", "Foreign direct investment, inflow (% of GDP)", "% of GDP"), (r"(?:r&d|research(?: and development)?) spending|spending on research(?: and development)?", "Research spending (% of GDP)", "% of GDP"),
       (r"(?:doctors|physicians)(?: per (?:1,?000|thousand)(?: people)?)?|number of doctors", "Doctors (per 1,000 people)", "per 1,000 people"), (r"internet users?|internet use|(?:share of )?people using the internet", "Internet users (%)", "% of people"),
       (r"population growth(?: rate)?", "Population growth (%)", "%"), (r"urban population|urbani[sz]ation(?: rate)?", "Urban population (%)", "%"), (r"population|number of people|number of inhabitants|people live|people are there|people", "Population", "people"),
       (r"life expectancy(?: at birth)?", "Life expectancy (years)", "years"), (r"infant mortality(?: rate)?", "Infant deaths (per 1,000 births)", "per 1,000 births"), (r"(?:fertility|birth) rate|births per woman|children per woman", "Births per woman", "births per woman"),
       (r"health(?:care)? spending per (?:capita|person)|spending on health(?:care)? per (?:capita|person)|health(?:care)? expenditure per (?:capita|person)", "Health spending per person (US$)", "$"), (r"health(?:care)? (?:spending|expenditure)|spending on health(?:care)?", "Health spending (% of GDP)", "% of GDP"),
       (r"education spending|spending on education", "Education spending (% of GDP)", "% of GDP"), (r"(?:adult )?literacy(?: rate)?", "Adult literacy (%)", "%"),
       ]
FILL = set("what what's whats is was were are the a an of in for on at how much many high big large did does do has have had there right now currently current latest today please tell me show give rate value level total size its it be per year years annual by to country countries which with that than from live our average amount number".split())
TOP, LOW = r"highest|largest|biggest|greatest|most|top(?: \d+| five| ten| three)?|richest|leading", r"lowest|smallest|least|fewest|poorest|bottom(?: \d+)?"
NUTR = {"calories": ("Energy", "KCAL"), "calorie": ("Energy", "KCAL"), "kcal": ("Energy", "KCAL"), "energy": ("Energy", "KCAL"), "protein": ("Protein", None), "fat": ("Total lipid (fat)", None), "carbs": ("Carbohydrate, by difference", None), "carbohydrates": ("Carbohydrate, by difference", None), "carbohydrate": ("Carbohydrate, by difference", None),
        "sugar": ("Sugars, Total", None), "sugars": ("Sugars, Total", None), "fiber": ("Fiber, total dietary", None), "fibre": ("Fiber, total dietary", None), "water": ("Water", None), "magnesium": ("Magnesium, Mg", None), "potassium": ("Potassium, K", None), "calcium": ("Calcium, Ca", None),
        "iron": ("Iron, Fe", None), "zinc": ("Zinc, Zn", None), "sodium": ("Sodium, Na", None), "phosphorus": ("Phosphorus, P", None), "selenium": ("Selenium, Se", None), "copper": ("Copper, Cu", None), "manganese": ("Manganese, Mn", None), "cholesterol": ("Cholesterol", None), "caffeine": ("Caffeine", None), "alcohol": ("Alcohol, ethyl", None),
        "saturated fat": ("Fatty acids, total saturated", None), "vitamin c": ("Vitamin C, total ascorbic acid", None), "vitamin a": ("Vitamin A, RAE", None), "vitamin d": ("Vitamin D (D2 + D3)", None), "vitamin e": ("Vitamin E (alpha-tocopherol)", None), "vitamin k": ("Vitamin K (phylloquinone)", None), "vitamin b6": ("Vitamin B-6", None), "vitamin b-6": ("Vitamin B-6", None),
        "vitamin b12": ("Vitamin B-12", None), "vitamin b-12": ("Vitamin B-12", None), "folate": ("Folate, total", None), "folic acid": ("Folic acid", None), "niacin": ("Niacin", None), "riboflavin": ("Riboflavin", None), "thiamin": ("Thiamin", None), "thiamine": ("Thiamin", None), "choline": ("Choline, total", None)}
# "an egg" means a whole egg, not the yolk: the usual form of everyday foods, by the exact name in the table
COMMON = {'egg': 'Egg, whole, raw, fresh',
          'milk': 'Milk, whole, 3.25% milkfat, with added vitamin D',
          'whole milk': 'Milk, whole, 3.25% milkfat, with added vitamin D',
          'almond': 'Nuts, almonds',
          'walnut': 'Nuts, walnuts, english',
          'cashew': 'Nuts, cashew nuts, raw',
          'peanut': 'Peanuts, all types, raw',
          'coffee': 'Beverages, coffee, brewed, prepared with tap water',
          'tea': 'Beverages, tea, black, brewed, prepared with tap water',
          'black tea': 'Beverages, tea, black, brewed, prepared with tap water',
          'green tea': 'Beverages, tea, green, brewed, regular',
          'rice': 'Rice, white, long-grain, regular, enriched, cooked',
          'white rice': 'Rice, white, long-grain, regular, enriched, cooked',
          'brown rice': "Rice, brown, long-grain, cooked (Includes foods for USDA's Food Distribution Program)",
          'olive oil': 'Oil, olive, salad or cooking',
          'avocado': 'Avocados, raw, all commercial varieties',
          'orange': 'Oranges, raw, all commercial varieties',
          'apple': "Apples, raw, with skin (Includes foods for USDA's Food Distribution Program)",
          'banana': 'Bananas, raw',
          'white bread': 'Bread, white, commercially prepared (includes soft bread crumbs)',
          'bread': 'Bread, white, commercially prepared (includes soft bread crumbs)',
          'whole wheat bread': 'Bread, whole-wheat, commercially prepared',
          'chicken breast': 'Chicken, broiler or fryers, breast, skinless, boneless, meat only, cooked, grilled',
          'chicken': 'Chicken, broiler or fryers, breast, skinless, boneless, meat only, cooked, grilled',
          'pizza': 'Pizza, cheese topping, regular crust, frozen, cooked',
          'salmon': 'Fish, salmon, Atlantic, wild, raw',
          'tuna': "Fish, tuna, light, canned in water, drained solids (Includes foods for USDA's Food Distribution Program)",
          'mozzarella': 'Cheese, mozzarella, whole milk',
          'tomato': 'Tomatoes, red, ripe, raw, year round average',
          'carrot': 'Carrots, raw',
          'broccoli': 'Broccoli, raw',
          'oat': 'Cereals, oats, regular and quick, not fortified, dry',
          'oatmeal': 'Cereals, oats, regular and quick, not fortified, dry',
          'yogurt': 'Yogurt, plain, whole milk',
          'greek yogurt': 'Yogurt, Greek, plain, whole milk',
          'honey': 'Honey',
          'sugar': 'Sugars, granulated',
          'strawberry': 'Strawberries, raw',
          'grape': 'Grapes, red or green (European type, such as Thompson seedless), raw',
          'lentil': 'Lentils, mature seeds, cooked, boiled, without salt',
          'tofu': 'Tofu, raw, firm, prepared with calcium sulfate',
          'potato': 'Potatoes, flesh and skin, raw',
          'ground beef': 'Beef, ground, 80% lean meat / 20% fat, raw',
          'pork': 'Pork, fresh, loin, whole, separable lean and fat, raw',
          'pasta': 'Pasta, cooked, enriched, without added salt',
          'butter': 'Butter, salted',
          'black bean': 'Beans, black, mature seeds, cooked, boiled, without salt',
          'kidney bean': 'Beans, kidney, red, mature seeds, cooked, boiled, without salt',
          'chickpea': 'Chickpeas (garbanzo beans, bengal gram), mature seeds, cooked, boiled, without salt',
          'dark chocolate': 'Chocolate, dark, 70-85% cacao solids',
          'milk chocolate': 'Candies, milk chocolate',
          'sweet potato': "Sweet potato, raw, unprepared (Includes foods for USDA's Food Distribution Program)",
          'pear': 'Pears, raw',
          'peach': 'Peaches, yellow, raw',
          'mango': 'Mangos, raw',
          'pineapple': 'Pineapple, raw, all varieties',
          'lemon': 'Lemons, raw, without peel',
          'turkey': 'Turkey, whole, meat only, cooked, roasted',
          'chia seed': 'Seeds, chia seeds, dried',
          'pumpkin seed': 'Seeds, pumpkin and squash seed kernels, dried',
          'sunflower seed': 'Seeds, sunflower seed kernels, dried',
          'orange juice': "Orange juice, raw (Includes foods for USDA's Food Distribution Program)",
          'beer': 'Alcoholic beverage, beer, regular, all',
          'red wine': 'Alcoholic beverage, wine, table, red',
          'wine': 'Alcoholic beverage, wine, table, red',
          'shrimp': 'Crustaceans, shrimp, raw',
          'quinoa': 'Quinoa, cooked',
          'mushroom': 'Mushrooms, white, raw',
          'red pepper': 'Peppers, sweet, red, raw',
          'beet': 'Beets, raw',
          'buckwheat': 'Buckwheat groats, roasted, cooked',
          'spinach': 'Spinach, raw'}
MONEY = {"euro": "Euro Zone", "euros": "Euro Zone", "hryvnia": "Ukraine", "hryvnias": "Ukraine", "pound sterling": "United Kingdom", "british pound": "United Kingdom", "british pounds": "United Kingdom", "yen": "Japan", "zloty": "Poland", "ruble": "Russia", "rubles": "Russia", "rouble": "Russia", "yuan": "China", "renminbi": "China",
         "swiss franc": "Switzerland", "canadian dollar": "Canada", "canadian dollars": "Canada", "australian dollar": "Australia", "mexican peso": "Mexico", "indian rupee": "India", "shekel": "Israel", "shekels": "Israel", "won": "Korea"}


FRIENDLY = {v: k.title().replace("Dr ", "DR ").replace("Usa", "").replace("Uk", "") for k, v in NAMES.items() if v and k in ("russia", "south korea", "north korea", "turkey", "egypt", "iran", "venezuela", "vietnam", "syria", "slovakia", "hong kong", "laos", "kyrgyzstan", "yemen", "ivory coast", "dr congo", "macau")}
FRIENDLY.update({"United States": "the United States", "United Kingdom": "the United Kingdom", "Netherlands": "the Netherlands", "Philippines": "the Philippines", "World": "the world", "European Union": "the European Union", "Euro area": "the euro area", "Gambia, The": "the Gambia", "Bahamas, The": "the Bahamas"})
SAY = {"Population": "The population of {c} was {v} in {y}.", "GDP (US$)": "The GDP of {c} was {v} in {y}.", "GDP per person (US$)": "GDP per person in {c} was {v} in {y}.", "GDP per person, PPP (int. $)": "GDP per person in {c}, adjusted for prices, was {v} in {y}.", "GDP growth (%)": "The economy of {c} grew by {v} in {y}.",
       "Births per woman": "There were {v} in {c} in {y}.", "Doctors (per 1,000 people)": "There were {v} doctors per 1,000 people in {c} in {y}.", "Internet users (%)": "{v} in {c} used the internet in {y}.", "Inequality (Gini index)": "The inequality (Gini) index of {c} was {v} in {y}.", "Infant deaths (per 1,000 births)": "There were {v} infant deaths per 1,000 births in {c} in {y}."}


def say(label, country, v, unit, y):
    c = FRIENDLY.get(country, country); x = num(v, unit)
    if label.startswith(("Doctors", "Infant")):
        x = num(v, "")
    if label == "GDP growth (%)" and v < 0:
        return f"The economy of {c} shrank by {num(-v, unit)} in {y}."
    t = SAY.get(label, label.split(" (")[0] + " in {c} was {v} in {y}.").format(c=c, v=x, y=y); return t[0].upper() + t[1:]


def big(v):
    for n, w in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(v) >= n:
            return f"{v / n:,.2f}".rstrip("0").rstrip(".") + f" {w}"
    return f"{v:,.0f}"


def num(v, unit):
    if unit == "$":
        return "$" + (big(v) if abs(v) >= 1e6 else f"{v:,.0f}")
    if unit == "people":
        return big(v) if abs(v) >= 1e6 else f"{v:,.0f}"
    if unit.startswith("international"):
        return f"{v:,.0f} {unit}"
    s = f"{v:,.1f}" if abs(v) >= 1 else f"{v:.2g}"
    return s + (unit if unit.startswith("%") else f" {unit}" if unit else "")


def neat(name):
    return re.sub(r"\s*\((?:Includes foods|European type).*?\)", "", name)


def amount(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def left(text, *spans):
    """The words nobody has explained yet."""
    for s in spans:
        if s:
            text = re.sub(rf"(?<![\w]){re.escape(s)}(?![\w])", " ", text, count=1)
    return [w for w in re.findall(r"[a-z0-9&'.%-]+", text) if w.strip(".'-") and w.strip(".'") not in FILL]


def stem(w):
    return w[:-3] + "y" if w.endswith("ies") and len(w) > 4 else w[:-2] if w.endswith(("oes", "shes", "ches", "xes")) else w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


class Tables:
    def __init__(self, data_dir):
        self.root = Path(data_dir) / "datasets"; self.cache = {}

    def file(self, name):
        f = self.root / name / f"{name}.sqlite"
        return f if f.exists() else None

    def rows(self, name, sql, *a):
        c = sqlite3.connect(f"file:{self.file(name).as_posix()}?mode=ro", uri=True, timeout=5)
        try:
            return c.execute(sql, a).fetchall()
        finally:
            c.close()

    def lookup(self, key, name, make):
        """A small in-memory list, rebuilt when the dataset was updated."""
        stamp = self.file(name).stat().st_mtime
        if self.cache.get(key, (None,))[0] != stamp:
            self.cache[key] = (stamp, make())
        return self.cache[key][1]

    def answer(self, question):
        """→ (text, title, why, kind of table) or None."""
        self.subject = ""
        q = re.sub(r"\s+", " ", question.lower().replace("’", "'").replace("?", " ").replace("!", " ")).strip(" .,")
        q = re.sub(r"(\w)'s\b", r"\1", q); q = re.sub(r"(?<=\w)[,;:](?=\s)", " ", q); q = re.sub(r"\s+", " ", q)
        from . import relroom
        got = relroom.answer(self.root.parent, q) if len(q.split()) <= 16 else None
        if got:
            self.subject = got[1]; return got
        if len(q.split()) > 16 or re.search(r"\b(?:why|cause|caused|causes|explain|predict|forecast|will|should|affect|effect|impact)\b", q):
            return None
        from . import science
        for name, f in (("science-facts", lambda x: science.answer(self, x)), ("us-treasury", self.treasury), ("software", self.software), ("diseases", self.diseases), ("foods", self.foods), ("world-economy", self.world)):
            if self.file(name):
                got = f(q)
                if got:
                    return got
        return None

    # ------------------------------------------------------------------------------------------ countries
    def countries(self):
        def make():
            d = {}
            for code, n, g in self.rows("world-economy", "select code,name,is_group from countries"):
                d[n.lower()] = (code, n, g)
            by = {v[1]: v for v in d.values()}
            for k, n in NAMES.items():
                if n is None or n in by:
                    d[k] = by.get(n)
            return d
        return self.lookup("countries", "world-economy", make)

    def find_countries(self, q):
        out, rest = [], q
        for k in sorted(self.countries(), key=len, reverse=True):
            m = re.search(rf"(?<![\w]){re.escape(k)}(?![\w])", rest)
            if m:
                if k == "us" and not re.search(r"\b(?:the|in|of|for) us\b|\bus (?:gdp|inflation|population|unemployment|life|debt|economy|national|government)\b", rest):
                    continue
                out.append((m.start(), k, self.countries()[k])); rest = rest[: m.start()] + "#" * len(k) + rest[m.end():]
        out.sort(); return [(k, c) for _, k, c in out], rest.replace("#", " ")

    def world(self, q):
        found, rest = self.find_countries(q)
        if any(c is None for _, c in found) or len(found) > 4:
            return None
        ind = span = None
        for rx, label, unit in IND:
            m = re.search(rf"\b(?:{rx})(?![\w])", rest)
            if m:
                if label is None:
                    return None
                ind, span = (label, unit), m.group(0); break
        if not ind:
            return None
        label, unit = ind; rest = rest.replace(span, " ", 1)
        years = [int(y) for y in re.findall(r"\b(19[6-9]\d|20[0-4]\d)\b", rest)]; rest = re.sub(r"\b(?:19[6-9]\d|20[0-4]\d)\b", " ", rest)
        series = bool(re.search(r"\b(?:since|between|from|over time|history|trend|by year|change|changed|and)\b", rest)) and len(found) == 1
        top = re.search(rf"\b(?:{TOP})\b", rest); low = re.search(rf"\b(?:{LOW})\b", rest)
        if top or low:
            rest = rest.replace((top or low).group(0), " ", 1)
        rest = re.sub(r"\b(?:since|between|from|over time|history|trend|by year|changed?|and|vs|versus|compare[ds]?|comparison|or|percent|dollars?|usd)\b", " ", rest)
        if left(rest):
            return None
        src = f"World Bank table, {label}"
        val = lambda code: dict(self.rows("world-economy", "select year,value from values_by_year v join indicators i using(indicator) where code=? and i.label=? order by year", code, label))
        if (top or low) and not found:
            if years:
                y = years[0]
            else:
                y = (self.rows("world-economy", "select year from country_values where indicator=? group by year having count(*)>=100 order by year desc limit 1", label) or [[None]])[0][0]
            R = self.rows("world-economy", f"select country,value from country_values where indicator=? and year=? order by value {'desc' if top else 'asc'} limit 10", label, y) if y else []
            if not R:
                return None
            total = self.rows("world-economy", "select count(*) from country_values where indicator=? and year=?", label, y)[0][0]
            return (f"{R[0][0]}, with {num(R[0][1], unit)} in {y}.\n\n{label}, {'highest' if top else 'lowest'} first ({total} countries have a value for {y}):\n" + "\n".join(f"{k}. {c}: {num(v, unit)}" for k, (c, v) in enumerate(R, 1)) + "\n\nSource: World Bank, World Development Indicators.", R[0][0], src, "ranking")
        if not found or top or low:
            return None
        lines = []; first = None
        for k, (code, name, _) in found:
            v = val(code)
            if not v:
                lines.append(f"{name}: the table has no value for “{label}”."); continue
            if series and len(found) == 1:
                a, b = (min(years), max(years) if len(years) > 1 else max(v)) if years else (max(v) - 10, max(v)); ys = [y for y in v if a <= y <= b]
                if len(ys) < 2:
                    return None
                if len(ys) > 15:
                    step = -(-len(ys) // 12); ys = sorted(set(ys[::step] + [ys[-1]]))
                return (f"{label} in {FRIENDLY.get(name, name)}:\n" + "\n".join(f"{y}: {num(v[y], unit)}" for y in ys) + "\n\nSource: World Bank, World Development Indicators. The Data tab draws the full line.", name, src, "series")
            y = years[0] if years else max(v)
            if y in v:
                lines.append(say(label, name, v[y], unit, y)); first = first or name
            else:
                n = min(v, key=lambda t: (abs(t - y), -t)); lines.append(f"The table has no value for {FRIENDLY.get(name, name)} in {y}. The nearest year is {n}. " + say(label, name, v[n], unit, n)); first = first or name
        if first is None:
            return None
        if not years and len(found) == 1:
            lines[-1] += " That is the newest year in the table."
        return ("\n".join(lines) + "\n\nSource: World Bank, World Development Indicators.", first, src, "value")

    # ------------------------------------------------------------------------------------------ US Treasury
    def treasury(self, q):
        years = re.findall(r"\b(19[89]\d|20[0-4]\d)\b", q); rest = re.sub(r"\b(?:19[89]\d|20[0-4]\d)\b", " ", q)
        m = re.search(r"\b(?:(?:us|u\.s\.|usa|american?|united states) )?(?:national|federal|public) debt(?: of (?:the )?(?:us|usa|united states|america))?\b|\b(?:us|u\.s\.|united states) (?:government )?debt\b", rest)
        if m and re.search(r"national debt|federal debt|\bus\b|u\.s\.|united states|america", rest) and "gdp" not in rest and not left(re.sub(r"\b(?:us|usa|united states|america|end)\b", " ", rest.replace(m.group(0), " "))):
            R = self.rows("us-treasury", "select date,total from national_debt where date like ? order by date desc limit 1", f"{years[0]}%") if years else self.rows("us-treasury", "select date,total from national_debt order by date desc limit 1")
            if R:
                return (f"The US national debt was ${R[0][1] / 1e12:.2f} trillion on {R[0][0]}" + (" (the last day of that year in the table)." if years else ", the newest day in the table.") + "\n\nSource: US Treasury, Debt to the Penny.", "National debt of the United States", "US Treasury table, national debt", "value")
        cur = next((k for k in sorted(MONEY, key=len, reverse=True) if re.search(rf"\b{k}\b", rest)), None)
        if cur and re.search(r"\bdollars?\b|\bexchange rate\b|\busd\b", rest) and not left(re.sub(r"\b(?:exchange|rates?|us|usd|dollars?|one|1|worth|against|convert|equal|and|vs)\b", " ", rest.replace(cur, " ", 1))):
            sql = "select date,currency,units_per_dollar,country from exchange_rates where country=? and units_per_dollar is not null"
            R = self.rows("us-treasury", sql + " and date like ? order by date desc limit 1", MONEY[cur], f"{years[0]}%") if years else self.rows("us-treasury", sql + " order by date desc limit 1", MONEY[cur])
            if R:
                d, c, v, land = R[0]
                return (f"One US dollar was {v:,.4g} {c.lower()} ({land}) on {d}. One {c.lower()} was ${1 / v:.4g}.\n\nThis is the Treasury's official quarterly rate, not today's market rate. Source: US Treasury.", c, "US Treasury table, exchange rates", "value")
        return None

    # ------------------------------------------------------------------------------------------ foods
    def food_names(self):
        def make():
            out = []
            for i, n, c in self.rows("foods", "select food_id,name,category from foods"):
                seg = [[stem(w) for w in re.findall(r"[a-z]+", s)] for s in n.lower().split(",")]
                group = len(seg) > 1 and set(seg[0]) & {"fish", "crustacean", "mollusk", "nut", "seed", "cheese", "beef", "pork", "lamb", "oil", "bean", "cereal", "vegetable", "fruit", "game", "mushroom", "bread", "spice"}
                out.append((i, n, c, set(sum(seg, [])), set(seg[0]) | (set(seg[1]) if group else set()), len(re.sub(r"\(.*?\)", "", n)), len(set(seg[1]) if group else set(seg[0]))))
            return out
        return self.lookup("foods", "foods", make)

    def foods(self, q):
        nut = next((k for k in sorted(NUTR, key=len, reverse=True) if re.search(rf"\b{re.escape(k)}\b", q)), None)
        if not nut:
            return None
        name, unit = NUTR[nut]
        U = self.rows("foods", "select nutrient_id,unit from nutrients where nutrient=?" + (" and unit=?" if unit else ""), *((name, unit) if unit else (name,)))
        if not U:
            return None
        nid, unit = U[0]; unit = {"KCAL": "kcal", "UG": "µg", "MG": "mg", "G": "g", "IU": "IU"}.get(unit, unit); rest = re.sub(rf"\b{re.escape(nut)}\b", " ", q, count=1)
        if re.search(r"\b(?:foods?|what|which)\b.*\b(?:rich(?:est)?|high(?:est)?|most|contains? the most|sources?|top)\b|\bbest sources?\b", rest):
            if left(re.sub(r"\b(?:foods?|rich(?:est)?|high(?:est)?|most|contains?|sources?|top|best|good|content)\b", " ", rest)):
                return None
            R = self.rows("foods", "select f.name,f.category,x.amount_per_100g from food_nutrients x join foods f using(food_id) where nutrient_id=? and category not in ('Spices and Herbs','Baby Foods','Fast Foods','Restaurant Foods','American Indian/Alaska Native Foods','Breakfast Cereals','Snacks','Sweets','Beverages','Soups, Sauces, and Gravies','Meals, Entrees, and Side Dishes') order by 3 desc limit 400", nid); out, seen = [], set()
            for n, c, v in R:
                w = re.findall(r"[a-z]+", n.lower()); key = " ".join(w[:2]) if w[0] in ("seeds", "nuts", "fish", "beef", "pork", "snacks", "beverages", "seaweed") else w[0]
                if key in seen or re.search(r"powder|dry|dried|concentrate|isolate|supplement|fortified|industrial|flour|meal\b|formula|mix\b|leavening|extract|crude", n.lower()):
                    continue
                seen.add(key); out.append(f"{len(out) + 1}. {n}: {v:,.4g} {unit}")
                if len(out) == 10:
                    break
            return (f"Foods with the most {nut}, per 100 g (one line per kind; powders, dried and fortified foods left out):\n" + "\n".join(out) + "\n\nSource: USDA FoodData Central, SR Legacy.", nut, f"USDA food table, {name}", "ranking") if out else None
        m = re.search(r"\b(?:in|of|does|do|has|have)\s+(?:(\d+)\s*(?:g|grams?)\s+(?:of\s+)?)?(?:an?\s+|one\s+|the\s+)?([a-z][a-z ,'-]+?)(?:\s+(?:have|has|contain|per 100 ?g(?:rams)?))?$", rest) or re.match(r"^\s*()([a-z][a-z ,'-]+)$", rest)
        if not m:
            return None
        grams = int(m.group(1)) if m.group(1) else 100; ask = [w for w in re.findall(r"[a-z]+", m.group(2)) if w not in FILL and w not in ("contain", "contains", "content", "food", "medium", "small", "g")]
        before = left(re.sub(r"\b(?:content|contain|contains|grams?|g|mg|much|100|there)\b|\d+", " ", rest[: m.start(2)]))
        if not ask or before or len(ask) > 5 or {"blood", "body", "brain", "urine", "sun", "world", "earth", "air", "human"} & set(ask):
            return None
        want = {stem(w) for w in ask}; best = None; self.subject = m.group(2).strip(); usual = COMMON.get(" ".join(ask[:-1] + [stem(ask[-1])]))
        for i, n, c, all_w, head, ln, parts in self.food_names():
            if want <= all_w and want & head:
                s = (3 * (len(want & head) >= parts) + 2 * ("raw" in all_w or "whole" in all_w and "milk" in head) + 1.5 * (not (all_w & {"dried", "canned", "frozen", "dehydrated", "cooked", "juice", "yolk", "oil", "buttermilk", "soymilk", "roll", "leaf", "babyfood", "reduced", "lowfat", "nonfat", "vegetable", "fruit", "imported", "chip", "powder", "sweetened", "baby", "fried", "substitute", "imitation", "bread", "overripe", "peel", "smoked", "breaded", "without", "syrup", "sauce", "pie"} - want)) - 1.5 * ("skin" in n.lower().split(", "))) - ln / 40 - (4 if c in ("Baby Foods", "Fast Foods", "Restaurant Foods", "American Indian/Alaska Native Foods") else 0)
                if best is None or s > best[0]:
                    best = (s, i, n)
        also = ""
        if usual:
            hit = next((r for r in self.food_names() if r[1] == usual), None); best = (0, hit[0], hit[1]) if hit else best
        if not best:
            return None
        if not usual:                                                      # a guess among several entries: say so and name others
            other = [n for i, n, c, w, h, ln, k in sorted(self.food_names(), key=lambda r: r[5]) if want <= w and want & h and n != best[2]][:3]
            also = "\n\nThis is the closest entry I found. Others: " + "; ".join(neat(x) for x in other) + "." if other else ""
        v = self.rows("foods", "select amount_per_100g from food_nutrients where food_id=? and nutrient_id=?", best[1], nid)
        if not v:                                                          # the usual entry has no value: another entry of the same food may
            alt = sorted((r for r in self.food_names() if want <= r[3] and want & r[4] and r[1] != best[2] and r[2] not in ("Baby Foods", "Fast Foods", "Restaurant Foods")), key=lambda r: ("raw" not in r[3], r[5]))
            for r in alt[:40]:
                v = self.rows("foods", "select amount_per_100g from food_nutrients where food_id=? and nutrient_id=? and amount_per_100g>0", r[0], nid)
                if v:
                    also = f"\n\n({neat(best[2])} has no {nut} value in the table, so this is a different entry.)"; best = (0, r[0], r[1]); break
        if not v:
            return (f"The food table lists {neat(best[2])}, but has no {nut} value for it.\n\nSource: USDA FoodData Central, SR Legacy.", neat(best[2]), f"USDA food table, {name}", "value")
        P = [p for p in self.rows("foods", "select amount,portion,grams from portions where food_id=? and grams between 5 and 500", best[1]) if p[1]]; P.sort(key=lambda p: ("medium" not in p[1].lower(), "large" not in p[1].lower(), abs(p[2] - 120)))
        extra = f" {'One' if P[0][0] == 1 else f'{P[0][0]:g}'} {P[0][1]} ({P[0][2]:g} g) has {amount(v[0][0] * P[0][2] / 100)} {unit}." if P and grams == 100 else ""
        return (f"{neat(best[2])}: {v[0][0] * grams / 100:,.4g} {unit} of {nut if nut != 'calories' else 'energy (calories)'} per {grams} g.{extra}{also}\n\nSource: USDA FoodData Central, SR Legacy.", neat(best[2]), f"USDA food table, {name}", "value")

    # ------------------------------------------------------------------------------------------ software
    def software(self, q):
        m = re.search(r"\bcve-\d{4}-\d{4,7}\b", q)
        if m:
            R = self.rows("software", "select cve,vendor,product,title,added,used_by_ransomware,description from exploited_vulnerabilities where cve=?", m.group(0).upper())
            if R:
                r = R[0]
                return (f"{r[3]} ({r[0]}).\n\n{r[6]}\n\nAttackers are known to use it; CISA listed it on {r[4]}." + (" Ransomware groups have used it." if r[5] == "Known" else "") + "\n\nSource: CISA Known Exploited Vulnerabilities.", f"{r[1]} {r[2]}", "CISA table", "record")
            return (f"{m.group(0).upper()} is not in CISA's list of vulnerabilities known to be exploited. That does not mean it is harmless.\n\nSource: CISA Known Exploited Vulnerabilities.", m.group(0).upper(), "CISA table", "record") if len(q.split()) <= 6 else None
        end = re.search(r"\b(?:end of (?:life|support)|eol|supported|support(?:ed)? (?:ends?|until)|support)\b", q); new = re.search(r"\b(?:latest|newest|current|last) (?:stable )?(?:version|release)\b", q); out = re.search(r"\b(?:released?|release date|come out|came out)\b", q)
        if not (end or new or out) or re.search(r"\b(?:how (?:much|many)|cost|price)\b", q):
            return None
        prod = self.lookup("products", "software", lambda: {k: v for a, n in self.rows("software", "select product,name from products") for k, v in ((n.lower(), (a, n)), (a.replace("-", " "), (a, n)))}); alias = {"node": "nodejs", "node.js": "nodejs", "postgres": "postgresql", "iphone os": "ios", "mac os": "macos", "golang": "go", "k8s": "kubernetes"}
        hit = next((k for k in sorted(set(prod) | set(alias), key=len, reverse=True) if re.search(rf"(?<![\w.]){re.escape(k)}(?![\w])", q)), None)
        if not hit:
            return None
        pid, name = prod[hit] if hit in prod else next((v for v in prod.values() if v[0] == alias[hit]), (None, None)); rest = q.replace(hit, " ", 1)
        if pid is None:
            return None
        self.subject = hit
        R = self.rows("software", "select release,released,supported_until,is_ended,latest_version,latest_date from releases where product=? order by released desc", pid); ver = next((r for r in sorted(R, key=lambda r: -len(r[0])) if re.search(rf"(?<![\w.]){re.escape(r[0].lower().replace('-', ' '))}(?![\w.])", rest.replace("-", " "))), None)
        note = ""
        if ver is None:                                                    # "windows 10" when the table has 10-22h2, 10-21h2 …: the line supported longest
            v = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", rest); same = [r for r in R if v and re.match(rf"{re.escape(v.group(1))}[-. ]", r[0]) and r[2]]
            if same and end:
                usual = [r for r in same if not re.search(r"lts|iot|-e\b|-e-", r[0])] or same             # special editions live longer: not what most people have
                ver = max(usual, key=lambda r: r[2]); longest = max(same, key=lambda r: r[2]); note = f" Special business or long-term editions run longer, the last until {longest[2]}." if longest[2] > ver[2] else ""; rest = rest.replace(v.group(1), " ", 1); ver = (v.group(1),) + tuple(ver[1:])
        rest = re.sub(r"\b(?:end of (?:life|support)|eol|supported|support(?:ed)?|ends?|until|latest|newest|current|last|stable|version|release[ds]?|date|come|came|out|when|still|longer|no|lts|long|die|expires?)\b", " ", rest.replace(ver[0].lower(), " ", 1) if ver else rest)
        if left(rest) or not R:
            return None
        tail = "\n\nSource: endoflife.date"
        if new and ver:
            return (f"The newest {name} {ver[0]} in the table is {ver[4]}" + (f", from {ver[5]}" if ver[5] else "") + "." + tail + ".", name, "software table", "value") if ver[4] else None
        if new and not ver:
            r = R[0]
            return (f"{name} {r[4] or r[0]}" + (f", from {r[5] or r[1]}" if r[5] or r[1] else "") + f" is the newest in the table (release line {r[0]}, first released {r[1]})." + tail + ". Newer versions may exist since the table was collected.", name, "software table", "value")
        if not ver:
            return None
        if out and not end:
            if self.rows("software", "select category from products where product=?", pid)[0][0] == "device":
                return None                                                # some device dates in the source are a few days off
            return (f"{name} {ver[0]} was released on {ver[1]}." + tail + ".", name, "software table", "value") if ver[1] else None
        from datetime import date
        if ver[2]:
            past = ver[2] < date.today().isoformat(); return ((f"No. Support for {name} {ver[0]} ended on {ver[2]}." if past else f"Yes. {name} {ver[0]} is supported until {ver[2]}.") if re.match(r"^(?:is|are|does)\b", q) else f"Support for {name} {ver[0]} {'ended' if past else 'ends'} on {ver[2]}.") + note + tail + ".", name, "software table", "value"
        return (f"{name} {ver[0]}: {'support has ended' if ver[3] else 'still supported'}, but the table gives no date." + tail + ".", name, "software table", "value") if ver[3] is not None else None

    # ------------------------------------------------------------------------------------------ diseases
    def diseases(self, q):
        m = re.search(r"\b(?:icd[- ]?10(?:[- ]?cm)?)(?: codes?)?\b", q)
        if not m:
            return None
        rest = re.sub(r"\b(?:codes?|for|of|the|what|is|a|an|disease|diagnosis)\b", " ", q.replace(m.group(0), " ")).strip(); rest = re.sub(r"\s+", " ", rest)
        c = re.fullmatch(r"[a-z]\d[0-9a-z](?:\.[0-9a-z]{1,4})?", rest)
        if c:
            R = self.rows("diseases", "select d.name,d.definition from codes c join diseases d using(disease_id) where system='ICD10CM' and code=? limit 5", rest.upper())
            return (f"ICD-10 {rest.upper()}: " + "; ".join(r[0] for r in R) + "." + (f"\n\n{R[0][1]}" if len(R) == 1 and R[0][1] else "") + "\n\nSource: Human Disease Ontology.", R[0][0], "disease table", "record") if R else None
        R = self.rows("diseases", "select disease_id,name from diseases where lower(name)=? union select d.disease_id,d.name from synonyms s join diseases d using(disease_id) where s.kind='exact' and lower(s.synonym)=? limit 3", rest, rest)
        if len(R) != 1:
            return None
        C = [r[0] for r in self.rows("diseases", "select code from codes where disease_id=? and system='ICD10CM' order by code", R[0][0])]
        return ((f"{R[0][1]}: ICD-10 {', '.join(C)}." if C else f"The disease table has {R[0][1]}, but no ICD-10 code for it.") + "\n\nSource: Human Disease Ontology. For billing, check the current official ICD-10-CM list.", R[0][1], "disease table", "record")
