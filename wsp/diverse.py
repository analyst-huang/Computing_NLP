"""Fresh mixed-language tasks. The wording is independent of the lookup probes.

Each record gives a small tool, two differently worded valid requests, and
one superficially related request that cannot be solved by that tool.
"""

from .probe import Case
from .synthetic import msg, request
from .workflows import schema
import random

RECORDS = [
    (
        "stash.item",
        "Move a sketch to a named collection in my art app.",
        "drawing:string:Sketch title;collection:string:Target collection name",
        (
            "My sketch 'Cobblestones' belongs under City Scenes. File it there please.",
            ["Cobblestones", "City Scenes"],
        ),
        ("把《小岛》这幅画移到叫「未完成」的收藏夹里。", ["小岛", "未完成"]),
        "If I moved my sketch 'Rue' to the collection City Scenes, how would I move it back? Explain only.",
    ),
    (
        "trip_odds",
        "Estimate the probability of missing a connection at an airport.",
        "airport:string:Three letter code;gap:integer:Time between flights in minutes;?international:boolean:International connection",
        ("Is a 45-minute connection at LHR risky?", ["LHR", 45]),
        (
            "Escala internacional de hora y media en MAD, ¿qué probabilidad hay de que pierda el vuelo?",
            ["MAD", 90, True],
        ),
        "What is the shortest *permitted* connection time at MAD under the airline's rules?",
    ),
    (
        "m_430",
        "Look up meteor shower sightings within a radius of a location on a specific day.",
        "center:string:City or landmark;day:string:Date YYYY-MM-DD;km:number:Radius in kilometers",
        (
            "Any meteor shower reports within 30 km of Girona on November 18th 2025?",
            ["Girona", "2025-11-18", 30],
        ),
        ("2025年8月12日，在西湖周围20公里内有人看到流星雨吗？", ["西湖", "2025-08-12", 20]),
        "Remind me a day before the next meteor shower in Girona.",
    ),
    (
        "diff_scores",
        "Return the signed change in a team's scores between games in the given order.",
        "scores:array:Ordered list of integer scores;?percent:boolean:Request relative changes",
        (
            "Our scores were 71, 82, 77, 64. How much did we go up or down each time?",
            [[71, 82, 77, 64]],
        ),
        (
            "Pour les scores 86, 90 et 72, donne les variations en pourcentage.",
            [[86, 90, 72], True],
        ),
        "Give me a forecast for game four, the first three scores were 86, 90, and 72.",
    ),
    (
        "copydesk.flag",
        "Add a private editorial flag on a manuscript page.",
        "document:string:Manuscript ID;page:integer:One-based page;note:string:Text of the note",
        (
            "Flag page 19 of MS-C with 'double-check this quote'.",
            ["MS-C", 19, "double-check this quote"],
        ),
        (
            "Ajoute la remarque « revoir le titre » à la page 4 du manuscrit ID LV9.",
            ["LV9", 4, "revoir le titre"],
        ),
        "Read back the editorial flags on page 3 of manuscript HH5.",
    ),
    (
        "lookup_bay",
        "Find the internal bay number for a woodworking project stored in the workshop.",
        "project:string:Project code;?shop:string:Workshop name",
        ("I can't find my project Z7 — which bay is it in?", ["Z7"]),
        ("Nel laboratorio Nord, in quale postazione è conservato il progetto T6?", ["T6", "Nord"]),
        "Move project Z7 from bay 12 to bay 4.",
    ),
    (
        "oven_convert",
        "Convert conventional oven directions to fan-assisted oven settings.",
        "temp:number:Conventional temperature;scale:string:C or F;minutes:integer:Original bake duration",
        ("Adapt 350 Fahrenheit for 25 minutes to my convection oven.", [350, "F", 25]),
        ("烤箱上下火180摄氏度，半小时。改用热风模式，需要怎么调整？", [180, "C", 30]),
        "How do I change my oven from 180 Celsius to display degrees Fahrenheit?",
    ),
    (
        "agenda.gaps",
        "Return free intervals in an existing personal agenda on one day.",
        "day:string:Date YYYY-MM-DD;?min_minutes:integer:Only gaps at least this long",
        ("Any windows of at least half an hour in my diary on 12 May 2031?", ["2031-05-12", 30]),
        ("Am 3. Juni 2031, wann habe ich Zeit?", ["2031-06-03"]),
        "Can you block out thirty minutes at noon in my agenda on May 12th 2031?",
    ),
    (
        "RsvCmp",
        "Compare auditorium seat locations and viewing angles for the same performance.",
        "show:string:Performance ID;seats:array:List of seat labels",
        ("For show G-19 which has the better view, A6 or B17?", ["G-19", ["A6", "B17"]]),
        ("请比较场次 MX4 的 E8、F3、L4 这三个座位的视野。", ["MX4", ["E8", "F3", "L4"]]),
        "For performance G-19 how much does B17 cost compared with A6?",
    ),
    (
        "plot.render",
        "Render an elevation profile of a hiking route to a file.",
        "trail:string:Route name;output_path:string:Exact file path;?shade:boolean:Shade under the profile",
        (
            "Plot the ups and downs on Oberon Loop in hike.svg, with shading beneath the line.",
            ["Oberon Loop", "hike.svg", True],
        ),
        (
            "Genera el perfil de elevación de Senda Roja y guárdalo en perfil.png.",
            ["Senda Roja", "perfil.png"],
        ),
        "Rename the Oberon Loop elevation graph file from hike.svg to profile.svg.",
    ),
    (
        "colourMix",
        "Blend two pigments according to the fraction of the first one, returning the resulting color.",
        "first:string:First pigment;second:string:Second pigment;amount:number:Fraction of first pigment from zero to one",
        ("What shade do I get combining 25% ochre and the rest indigo?", ["ochre", "indigo", 0.25]),
        ("一半 vermilion 一半 chalk，混在一起是什么颜色？", ["vermilion", "chalk", 0.5]),
        "How much ochre and indigo should I mix to match my sample color #667123?",
    ),
    (
        "thumbnailBatch",
        "Generate square thumbnails from a list of image files.",
        "files:array:List of local filenames;size:integer:Edge length in pixels;?overwrite:boolean:Allow replacement",
        (
            "I'd like 128 px square previews for A.jpg, B.jpg, and C.png.",
            [["A.jpg", "B.jpg", "C.png"], 128],
        ),
        (
            "Crée des miniatures de 64 pixels pour feu.png et mer.png, sans écraser les fichiers existants.",
            [["feu.png", "mer.png"], 64, False],
        ),
        "Which of the files A.jpg, B.jpg, C.png already has a 128 px thumbnail?",
    ),
    (
        "editor.locate",
        "Find line numbers containing an exact string in one text file.",
        "path:string:Filename;needle:string:Literal search term;?case_sensitive:boolean:Distinguish capitals",
        (
            "Which lines in draft.txt contain the phrase 'good morning'?",
            ["draft.txt", "good morning"],
        ),
        ("在 index.csv 中查找有 'OK' 的行，大小写无所谓。", ["index.csv", "OK", False]),
        "Replace all occurrences of 'good morning' in draft.txt with 'bonjour'.",
    ),
    (
        "num_bins",
        "Compute an equal-width histogram of a set of real numbers.",
        "values:array:Observations;bins:integer:Count of bins",
        (
            "Group the measurements 4.1, 8.5, 9.2, 9.3, 9.8 in two equal ranges and show the counts.",
            [[4.1, 8.5, 9.2, 9.3, 9.8], 2],
        ),
        (
            "Für 2, 4, 8, 9, 11, 13 erstelle ein Histogramm mit drei Klassen.",
            [[2, 4, 8, 9, 11, 13], 3],
        ),
        "What are the frequencies of letters in the string 'greetings'?",
    ),
    (
        "bread.machine",
        "Set up automatic bread mixing to start at a specific time of day.",
        "program:string:Program code;start:string:Time HH:MM, 24 hour format;?knead_twice:boolean:Repeat the kneading cycle",
        (
            "Start my bread maker at 7 this evening on P4. Have it knead twice.",
            ["P4", "19:00", True],
        ),
        ("Programma P2, inizio alle sei e trenta di mattina, grazie.", ["P2", "06:30"]),
        "What time is my bread maker scheduled to run program P4?",
    ),
    (
        "stitch",
        "Join a list of short sound recordings with silence between them.",
        "tracks:array:Ordered filenames;pause_ms:integer:Pause duration in milliseconds",
        (
            "Join one.wav to two.wav with half a second of silence at the seam.",
            [["one.wav", "two.wav"], 500],
        ),
        (
            "把 cat.wav 和 dog.wav 按这个顺序合成一段，中间停顿一秒。",
            [["cat.wav", "dog.wav"], 1000],
        ),
        "Split field.wav in two at the first moment of silence.",
    ),
    (
        "depot.slot",
        "Book a parcel drop-off appointment at a depot.",
        "location:string:Depot name;date:string:ISO date;time:string:Time in HH:MM",
        (
            "Bayside depot, 3 PM on June 6, 2030. Reserve me a slot to drop off a parcel.",
            ["Bayside", "2030-06-06", "15:00"],
        ),
        (
            "Quiero reservar en Aurora para dejar mi paquete el 3 de mayo de 2030 a las diez.",
            ["Aurora", "2030-05-03", "10:00"],
        ),
        "I'm hoping to drop a parcel at Bayside, are there any other depots nearby?",
    ),
    (
        "unpack_minutes",
        "Extract decisions recorded in a meeting transcript held in the archive.",
        "meeting_id:string:Meeting ID;?team:string:Restrict to one team",
        ("What did we decide in meeting BF-81?", ["BF-81"]),
        ("会谈 K7 中，设计组有哪些已经定下来的事？", ["K7", "设计组"]),
        "Upload my transcript for meeting BF-81 to the archive.",
    ),
    (
        "dialect.tag",
        "Classify the regional dialect of a short passage.",
        "passage:string:Original passage;?alternatives:integer:How many candidates to report",
        ("What dialect might this be, 'yonder by the creek'?", ["yonder by the creek"]),
        ("「なんでやねん」の方言候補を2つ挙げてください。", ["なんでやねん", 2]),
        "Rewrite 'yonder by the creek' in modern standard English.",
    ),
    (
        "rail.seat_map",
        "Return the seating plan for a carriage on a service.",
        "service:string:Train service identifier;car:integer:Carriage number;?deck:string:upper or lower",
        ("I'd like to see the layout upstairs in coach 7 of train 8L12.", ["8L12", 7, "upper"]),
        ("列车 Z85 的第6车厢座位是怎么排的？", ["Z85", 6]),
        "What's the current delay of train Z85?",
    ),
]


def tool(i):
    name, desc, params, *_ = RECORDS[i]
    req, opt = {}, {}
    for part in params.split(";"):
        k, t, d = part.split(":", 2)
        prop = dict(type=t, description=d)
        if t == "array":
            prop["items"] = {"type": "number" if i in {3, 13} else "string"}
        (opt if k.startswith("?") else req)[k.lstrip("?")] = prop
    return schema(name, desc, req, opt)


def suite(split):
    rng = random.Random(2707)
    cases = []
    start = {"mix": 0, "mix_hold": 10}[split]
    pool = list(range(start, start + 10))
    for i in pool:
        t = tool(i)
        names = t["parameters"]["properties"]
        _, _, _, a, b, reject = RECORDS[i]
        for j, (q, args) in enumerate((a, b, (reject, []))):
            expected = [request(t["name"], **dict(zip(names, args)))] if args else []
            for width in (1, 6):
                available = [t] + [
                    tool(k) for k in rng.sample([p for p in pool if p != i], width - 1)
                ]
                rng.shuffle(available)
                label = ["english", "other_language", "unsupported"][j]
                cases.append(
                    Case(f"mix{i}_{j}_{width}", label, [msg(q)], available, expected, t["name"])
                )
    return sorted(cases, key=lambda c: c.group)
