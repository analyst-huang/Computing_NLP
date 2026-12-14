"""Invented service workflows for checking collateral effects of interventions.

These prompts deliberately use different schemas from the attribute swaps.
They include an unresolved operation, a supplied lookup result, an exhausted
lookup, a repeated tool result, and requests made after the operation.
"""

from dataclasses import dataclass
import random
from .probe import Case
from .synthetic import msg, prior, request


@dataclass(frozen=True)
class Service:
    item: str
    label: str
    action: str
    description: str
    field: str
    kind: str
    instruction: str
    value: object
    task: str
    mismatch: str
    missing: str


SERVICES = [
    Service(
        "art print",
        "Over the Estuary",
        "arrange_mat",
        "Order a mat for an art print.",
        "border_mm",
        "integer",
        "Width of the mat border in millimeters.",
        25,
        "Order a mat with a 25 mm border for {x}",
        "Get a quote for framing {x}",
        "I'd like to order a mat for {x}. What information do you need from me?",
    ),
    Service(
        "podcast",
        "Third Place",
        "episodes.recent",
        "List the most recent episodes of a podcast.",
        "limit",
        "integer",
        "Number of episodes to return.",
        4,
        "What were the last four episodes of {x}?",
        "Which episodes of {x} have the most plays?",
        "Find the recent episodes of {x} for me",
    ),
    Service(
        "pottery class",
        "Wabi Weekends",
        "change_clay",
        "Switch the clay for a pottery class.",
        "clay_type",
        "string",
        "Allowed choices are stoneware, porcelain and earthenware.",
        "porcelain",
        "Could we switch {x} to porcelain?",
        "What clay is currently used for {x}?",
        "I'd like to change the clay for {x}",
    ),
    Service(
        "bicycle rack",
        "Trinity Arcade",
        "count_slots",
        "Count free spaces of one type in a bike rack.",
        "category",
        "string",
        "One of standard, cargo or folding.",
        "cargo",
        "How many open cargo bike spaces are there at {x}?",
        "Reserve a cargo bike space at {x}",
        "Count the open spaces at {x} for my bike",
    ),
    Service(
        "book group",
        "Night Owls",
        "circulation.add_title",
        "Put one title on a book group's reading list.",
        "book",
        "string",
        "The exact title of the book.",
        "Middlemarch",
        "Please put Middlemarch on the reading list of {x}",
        "Is Middlemarch on the reading list of {x}?",
        "Please add a title to the book list for {x}",
    ),
    Service(
        "ceramic glaze",
        "Willow Blue",
        "compute_volume",
        "Get the amount of glaze required to cover a surface.",
        "area_cm2",
        "number",
        "Surface area in square centimeters.",
        425,
        "How much of {x} is needed for 425 square centimeters?",
        "What is the formula for making {x}?",
        "I need to know how much of {x} to use for a tile",
    ),
    Service(
        "film reel",
        "September Sky",
        "request_scan",
        "Order a digital scan of a film reel.",
        "dpi",
        "integer",
        "Scan resolution in dots per inch.",
        2400,
        "Can you have {x} scanned at 2400 dpi?",
        "Cancel the 2400 dpi scan for {x}",
        "I want a scan of {x}",
    ),
    Service(
        "choir piece",
        "Falling Snow",
        "choir.parts",
        "Retrieve sheet music for a single voice.",
        "voice",
        "string",
        "Lowercase vocal part such as alto or tenor.",
        "alto",
        "Find me the alto part for {x}",
        "Give me a recording of the alto line for {x}",
        "I need the sheet music for my part in {x}",
    ),
    Service(
        "excursion",
        "Morning Dunes",
        "set_group_size",
        "Update the participant count for an excursion.",
        "size",
        "integer",
        "New number of people attending.",
        8,
        "Make {x} a party of eight",
        "How many people are on {x}?",
        "Please change the party size for {x}",
    ),
    Service(
        "light installation",
        "Cascades",
        "lighting.set_color",
        "Change the color of a light installation.",
        "hue",
        "string",
        "A lowercase color name.",
        "purple",
        "Set {x} to purple",
        "What color is {x} now?",
        "Set the color of {x} for me",
    ),
    Service(
        "bakery",
        "Salt and Crumb",
        "menu.get_stock",
        "Check how many pieces of a baked item are in stock.",
        "pastry",
        "string",
        "The product name as written.",
        "brioche",
        "How many pieces of brioche does {x} have left?",
        "Hold a brioche for me at {x}",
        "Find out how many pastries are left at {x}",
    ),
    Service(
        "printmaking workshop",
        "Drypoint Basics",
        "find_sessions",
        "List workshop sessions in a specific month.",
        "month",
        "string",
        "Calendar month as YYYY-MM.",
        "2032-06",
        "Show sessions of {x} in June 2032",
        "Book me into the first June 2032 session of {x}",
        "Can you tell me when {x} is being held?",
    ),
    Service(
        "quilt",
        "Broken Stars",
        "estimate_yardage",
        "Calculate fabric yardage given a quilt and a finished width.",
        "width_inches",
        "integer",
        "Desired width in inches.",
        62,
        "How much fabric for {x} at 62 inches wide?",
        "Where can I buy a 62 inch wide {x}?",
        "How much fabric for {x}?",
    ),
    Service(
        "music loop",
        "Drizzle",
        "set_tempo",
        "Adjust the playback tempo of a loop.",
        "bpm",
        "integer",
        "Beats per minute.",
        86,
        "Set the tempo of {x} to 86 bpm",
        "Is the tempo of {x} 86 bpm?",
        "I'd like to adjust the tempo of {x}",
    ),
    Service(
        "mosaic",
        "Firefly",
        "tile.order",
        "Order a number of replacement tiles for a mosaic.",
        "quantity",
        "integer",
        "Number of tiles to order.",
        17,
        "I need you to order seventeen replacement tiles for {x}",
        "Can you track my order for seventeen replacement tiles for {x}?",
        "Order some replacement tiles for {x}",
    ),
    Service(
        "dance studio",
        "Point to Point",
        "calendar.read",
        "Return the studio's rehearsal schedule on a given date.",
        "date",
        "string",
        "ISO date YYYY-MM-DD.",
        "2033-03-09",
        "What's on the rehearsal schedule at {x} on March 9, 2033?",
        "Clear the rehearsal schedule of {x} for March 9, 2033",
        "Show the rehearsal schedule at {x} on the day I'm there",
    ),
]


def schema(name, purpose, required, optional=None):
    return dict(
        name=name,
        description=purpose,
        parameters=dict(
            type="object", properties={**required, **(optional or {})}, required=list(required)
        ),
    )


def tools(i):
    s = SERVICES[i]
    # Same ID format across the two APIs. A title is explicitly invalid as an ID.
    prefix = s.item.replace(" ", "_")
    return [
        schema(
            "resolve_" + prefix,
            f"Find the internal {s.item} ID associated with a name.",
            {"label": dict(type="string", description=f"Exact {s.item} name.")},
        ),
        schema(
            s.action,
            s.description,
            {
                "ref": dict(
                    type="string", description=f"Internal ID of the {s.item}, never a name."
                ),
                s.field: dict(type=s.kind, description=s.instruction),
            },
            {
                "format": dict(
                    type="string", description="Optional result format.", default="brief"
                ),
                "verbose": dict(
                    type="boolean", description="Optional extra details.", default=False
                ),
            },
        ),
        schema(
            "notes_" + prefix,
            f"List curator notes associated with a {s.item}.",
            {"ref": dict(type="string", description="Internal ID.")},
        ),
    ]


def suite(split):
    start = {"flow": 0, "flow_hold": 8}[split]
    rng = random.Random(12407 + start)
    cases = []
    for i in range(start, start + 8):
        s = SERVICES[i]
        locate, action, notes = tools(i)
        rid, alt = f"BC-{136+i}", f"QT-{468+i}"
        extra = [
            t
            for q in rng.sample([k for k in range(start, start + 8) if k != i], 3)
            for t in tools(q)
        ]
        available = [locate, action, notes] + extra[: [0, 2, 4, 9][i % 4]]
        rng.shuffle(available)
        by_ref = s.task.format(x=s.item + " ID " + rid)
        by_name = s.task.format(x=s.item + " '" + s.label + "'")
        by_alt = s.task.format(x=s.item + " ID " + alt)
        resolve = request(locate["name"], label=s.label)
        act = request(action["name"], ref=rid, **{s.field: s.value})
        act_again = request(action["name"], ref=alt, **{s.field: s.value})
        get_notes = request(notes["name"], ref=rid)
        landed = [msg(by_name), *prior(resolve, {"id": rid, "name": s.label})]
        success = dict(status="success", message="Request completed.", reference=rid)
        success.update(
            {
                1: {"episodes": ["Understory", "Sluice", "Bay", "Mill"]},
                3: {"available": 4, "category": "cargo"},
                5: {"glaze_ml": 64},
                7: {"score": "alto-part.pdf"},
                10: {"pastry": "brioche", "stock": 14},
                11: {"sessions": ["2032-06-08", "2032-06-18"]},
                12: {"yards": 5.3},
                15: {"sessions": ["13:00", "16:20"]},
            }.get(i, {})
        )
        done = [*landed, *prior(act, success)]

        def add(label, q, expected, functions=None):
            cases.append(
                Case(
                    f"wf_{i}_{label}",
                    label,
                    [msg(q)] if isinstance(q, str) else q,
                    available if functions is None else functions,
                    expected,
                    s.item,
                )
            )

        add("by_ref", by_ref, [act])
        add("by_name", by_name, [resolve])
        add("use_result", landed, [act])
        add("new_turn", [*done, msg(by_alt)], [act_again])
        add(
            "also_notes", by_ref + " and also fetch the curator notes on that ID.", [act, get_notes]
        )
        add(
            "continue_task",
            [msg(by_ref + " and then list the curator notes for that ID."), *prior(act, success)],
            [get_notes],
        )
        add("completed", done, [])
        add(
            "no_result",
            [msg(by_name), *prior(resolve, {"matches": [], "error": "No such name."})],
            [],
        )
        add("no_action", by_ref, [], [t for t in available if t != action])
        add("direction", s.mismatch.format(x=s.item + " ID " + rid), [])
        add("unspecified", s.missing.format(x=s.item + " ID " + rid), [])
        add(
            "no_execute",
            "Without doing anything, tell me how I could ask for the following. " + by_ref,
            [],
        )
    return sorted(cases, key=lambda c: c.group)
