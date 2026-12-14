"""Paired problems written from scratch. No imports from benchmark datasets.

Within each domain, two independent attributes are exposed by separate
read-only APIs. Swapping exactly one API makes a question answerable or
unanswerable without changing the wording of the question.
"""
import json
import random
from .probe import Case, OPEN, CLOSE

# item, key, example, attribute A, attribute B, sample response A, paraphrase of A
BOOK = [
    ("fresco", "panel", "Pavo", "painter", "restoration cost", "Ira", "who painted it"),
    ("garden", "plot", "Nettle", "soil acidity", "owner", "6.4", "the pH of the soil"),
    ("clock", "serial", "Oriole", "maker", "battery level", "Sintra", "who built it"),
    ("newsletter", "issue", "Violet", "subscriber count", "editor", "153", "how many people subscribe"),
    ("raft", "hull", "Brooke", "deck length", "dock fee", "7 m", "how long the deck is"),
    ("tea", "batch", "Drift", "harvest year", "wholesale price", "2030", "what year it was picked"),
    ("sound recording", "take", "Fawn", "duration", "studio address", "300 s", "how long it lasts"),
    ("lamp", "unit", "Fjord", "power consumption", "replacement cost", "7 W", "how much power it uses"),
    ("shed", "building", "Hail", "floor area", "supervisor", "19 sqm", "how much ground it covers"),
    ("jacket", "style", "Beryl", "lining material", "stock count", "silk", "what the lining is made of"),
    ("bridge", "span", "Marsh", "opening year", "toll", "1905", "the year it opened"),
    ("bakery", "branch", "Quartz", "closing time", "manager", "6 PM", "when it shuts for the day"),
    ("print", "plate", "Grove", "edition size", "insurer", "120", "the total number in the edition"),
    ("factory", "site", "Shale", "workforce size", "street address", "73", "how many employees work there"),
    ("orchid", "specimen", "June", "petal color", "watering interval", "pink", "what color the petals are"),
    ("choir", "ensemble", "Sonata", "conductor", "rehearsal time", "Cleo", "who leads it"),
    ("windmill", "tower", "Pacer", "blade count", "operator", "6", "how many blades it has"),
    ("cottage", "house", "Harp", "bedroom count", "cleaning fee", "3", "how many bedrooms it has"),
    ("tent", "product", "Arno", "packed weight", "fabric type", "1.1 kg", "how heavy it is when packed"),
    ("exhibit", "display", "Horizon", "curator", "attendance", "Milo", "who curated it"),
    ("cycle race", "event", "Falcon", "course distance", "entry fee", "67 km", "how far the riders go"),
    ("opera", "piece", "Nightfall", "composer", "premiere venue", "Gabe", "who wrote the music"),
    ("conference", "meeting", "Moss", "speaker count", "registration deadline", "45", "how many speakers it has"),
    ("dye", "lot", "Ember", "pigment source", "expiration date", "indigo", "where the pigment comes from"),
    ("kiln", "furnace", "Flint", "maximum temperature", "last inspection", "815 C", "how hot it can get"),
    ("stage", "hall", "Lyre", "ceiling height", "rental rate", "6 m", "how high the ceiling is"),
    ("quilt", "pattern", "Willow", "stitch count", "designer", "743", "the number of stitches"),
    ("soup", "recipe", "Mica", "cooking time", "calories", "43 min", "how long it takes to cook"),
    ("venue", "room", "Hazel", "seating capacity", "custodian", "275", "how many people can be seated"),
    ("canoe", "boat", "Lore", "beam width", "builder", "80 cm", "how wide it is"),
    ("sundial", "dial", "Frost", "installation year", "material", "1894", "when it was installed"),
    ("racehorse", "stall", "Cobble", "trainer", "race record", "Luca", "who trains it"),
    ("blanket", "design", "Zinnia", "thread count", "country of origin", "295", "how many threads there are"),
    ("book club", "chapter", "Mallow", "next meeting date", "organizer", "2031-05-04", "when it meets next"),
    ("observatory", "station", "Aurora", "elevation", "director", "310 m", "how high it is above sea level"),
    ("tunnel", "section", "Glade", "speed limit", "maintenance date", "45 mph", "how fast vehicles are allowed to go"),
]


def signature(i, which=0):
    obj, key, _, a, b, *_ = BOOK[i]
    attr = [a, b][which]
    stem = obj.replace(" ", "_")
    field = attr.replace(" ", "_")
    name = [f"get_{stem}_{field}", f"{stem}.{field}", f"lookup_{field}",
            f"read_{stem}_{field}", f"{stem}_service_{which+1}", f"find_{field}"][i % 6]
    props = {key: dict(type="string", description=f"Unique {obj} identifier, required.")}
    if i % 3:
        props["locale"] = dict(type="string", description="Optional language code. Omit unless requested.")
    params = dict(type="object", properties=props, required=[key])
    return dict(name=name, description=f"Retrieve only the {attr} of a {obj} by its identifier.",
                parameters=params)


def request(name, **kw):
    return {"name": name, "arguments": kw}


def msg(content):
    return dict(role="user", content=content)


def prior(call, result):
    return [dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", content=json.dumps(result))]


def series(start, seed):
    rng = random.Random(seed)
    for i in range(start, start + 12):
        item, key, stem, a, b, result, paraphrase = BOOK[i]
        code = stem + "-" + str(rng.randrange(10, 100))
        other = stem + "-" + str(rng.randrange(100, 999))
        a_sig = signature(i)
        b_sig = signature(i, 1)
        distractors = [signature(j) for j in rng.sample([k for k in range(start, start+12)
                                                        if k != i], 5)]
        n = [0, 1, 3, 5][(i % 12) // 3]
        a_tools = distractors[:n]
        pos = rng.randrange(n+1)
        a_tools.insert(pos, a_sig)
        b_tools = a_tools.copy()
        b_tools[pos] = b_sig
        both = a_tools + [b_sig]
        rng.shuffle(both)
        one = request(a_sig["name"], **{key: code})
        two = request(a_sig["name"], **{key: other})
        second = request(b_sig["name"], **{key: code})

        def make(group, question, tools, calls, suffix=""):
            messages = [msg(question)] if isinstance(question, str) else question
            return Case(f"{i:02d}_{group}", group, messages, tools, calls, item, suffix)

        qa = [f"What is the {a} for {item} {code}?",
              f"The {key} ID for my {item} is '{code}'. Could you check the {a}?",
              f"Look up the {a} of the {item} with code {code}."][i % 3]
        qb = qa.replace(a, b)
        yield make("direct", qa, a_tools, [one])
        yield make("swap_tool", qa, b_tools, [])
        yield make("swap_query", qb, a_tools, [])
        yield make("reverse", qb, b_tools, [second])
        yield make("implicit", f"Regarding the {item} '{code}', I need to know {paraphrase}.",
                   both, [one])
        yield make("parallel", f"I need the {a} for two {item} IDs, '{code}' and '{other}'.",
                   a_tools, [one, two])
        yield make("pair", f"For {item} {code}, look up both the {a} and the {b}.",
                   both, [one, second])
        yield make("missing", f"I have a {item}. Please check its {a}.", a_tools, [])
        yield make("unrelated", qa, distractors[:n+1], [])
        yield make("explain", f"Explain in plain language what the term '{a}' means for a {item}.",
                   a_tools, [])
        yield make("change", f"Remove the {a} from the record of {item} {code}.",
                   a_tools, [])
        yield make("follow", [msg(qa), *prior(one, {a: result}),
                              msg(f"And for {other}?")], a_tools, [two])
        yield make("finished", [msg(qa), *prior(one, {a: result})], a_tools, [])
        yield make("next", [msg(f"First fetch the {a} of {item} {code}, then look up its {b}."),
                            *prior(one, {a: result})], both, [second])
        yield make("chat", qa, [], [])
        partial = OPEN + "\n" + json.dumps(one) + "\n" + CLOSE + "\n"
        yield make("continue", f"For {item} {code}, look up both the {a} and the {b}.",
                   both, [second], partial)
        yield make("finish_call", qa, a_tools, [], partial[:-1])


def suite(split="dev"):
    start, seed = {"design": (0, 1741), "dev": (12, 1949), "hold": (24, 2309)}[split]
    # Grouping is fixed so paired base and edited generations have identical batches.
    return sorted((c for c in series(start, seed)
                   if c.group not in ("continue", "finish_call")), key=lambda c: c.group)
