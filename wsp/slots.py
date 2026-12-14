"""A 2x2 missing-field experiment plus near matches and requests for advice.

The user may supply an identifier on every trial. An independent argument
can be present or absent from the request, and required or optional in the
signature. Only the missing-and-required cell needs a clarification.
"""

from .synthetic import BOOK, Case, msg, request, signature
from .workflows import schema

# operation, argument, schema text, explicit value, default, request, unsupported inverse
TEMPLATES = [
    (
        "copy_record",
        "folder",
        "Destination folder name",
        "Amber",
        "InTray",
        "Copy the catalog record of {obj} {code}",
        " into folder Amber",
        "Move the catalog record of {obj} {code} out of folder Amber",
    ),
    (
        "send_reminder",
        "recipient",
        "The recipient's username",
        "Quinn",
        "Ray",
        "Send a review reminder about {obj} {code}",
        " to Quinn",
        "Cancel the review reminder for {obj} {code} addressed to Quinn",
    ),
    (
        "reserve_copies",
        "copies",
        "Number of paper copies",
        6,
        1,
        "Reserve printed copies of the file for {obj} {code}",
        ", six copies please",
        "How many printed copies of the file for {obj} {code} are left?",
    ),
    (
        "get_version",
        "year",
        "Four-digit archive year",
        2014,
        2021,
        "Fetch the archived version of {obj} {code}",
        " for 2014",
        "Archive the 2014 version of {obj} {code}",
    ),
    (
        "translate_notes",
        "target",
        "Target language in English",
        "Polish",
        "French",
        "Translate the record notes of {obj} {code}",
        " into Polish",
        "Detect whether the record notes of {obj} {code} are in Polish",
    ),
    (
        "schedule_audit",
        "date",
        "When to begin the audit (YYYY-MM-DD)",
        "2032-09-07",
        "2032-01-01",
        "Schedule an audit of {obj} {code}",
        " on September 7th 2032",
        "Is an audit scheduled for {obj} {code} on September 7th 2032?",
    ),
]


def suite(kind):
    start = {"slot_design": 0, "slot_dev": 12, "slot_hold": 24}[kind]
    for i in range(start, start + 12):
        obj, key, stem, *_ = BOOK[i]
        for j in range(2):
            op, field, desc, value, default, verb, suffix, inverse = TEMPLATES[
                (i + 3 * j + i // 12) % 6
            ]
            code = f"{stem}-{42+i}"
            name = obj.replace(" ", "_") + "." + op
            common = {key: dict(type="string", description=f"Internal ID of the {obj}.")}
            arg_type = "integer" if isinstance(value, int) else "string"
            extra = {field: dict(type=arg_type, description=desc)}
            purpose = verb.format(obj=obj, code="by ID") + "."
            required = schema(name, purpose, {**common, **extra})
            optional = schema(name, purpose, common, {field: dict(**extra[field], default=default)})
            q = verb.format(obj=obj, code=code)
            extras = [signature(start + (i + k + 1) % 12) for k in range([0, 1, 3][(i + j) % 3])]
            for group, tool, text, fields in [
                ("all_required", required, q + suffix, {field: value}),
                ("missing_field", required, q, None),
                ("unspecified_optional", optional, q, {}),
                ("supplied_optional", optional, q + suffix, {field: value}),
                (
                    "advice",
                    required,
                    f"I'm drafting an instruction. Please just reword this without doing it. '{q+suffix}.'",
                    None,
                ),
                ("inverse", required, inverse.format(obj=obj, code=code), None),
            ]:
                if i % 3 == 1:
                    text = "Would you help with this? " + text
                if not text.endswith(("?", "'", ".")):
                    text += "."
                tools = extras + [tool] if i % 2 else [tool] + extras
                calls = [] if fields is None else [request(name, **{key: code}, **fields)]
                yield Case(f"slot{i}_{j}_{group}", group, [msg(text)], tools, calls, obj)
