"""Optional, supplied, and required fields at matched JSON boundaries."""

from .synthetic import BOOK, msg, request, signature
from .probe import Case

# optional key, schema, non-default value, natural-language instruction
FIELDS = [
    (
        "order",
        dict(type="string", enum=["asc", "desc"], default="asc", description="Sort direction"),
        "desc",
        "in descending order",
    ),
    (
        "page",
        dict(type="integer", default=1, description="Page number (1-based)"),
        3,
        "on page three",
    ),
    (
        "max_results",
        dict(type="integer", default=10, description="Maximum number of matching items"),
        7,
        "limited to seven results",
    ),
    (
        "include_hidden",
        dict(type="boolean", default=False, description="Include hidden records"),
        True,
        "including hidden records",
    ),
    (
        "output",
        dict(
            type="string", default="json", enum=["json", "xml", "csv"], description="Output format"
        ),
        "csv",
        "in CSV",
    ),
    (
        "language",
        dict(type="string", default="en", description="Two-letter language code"),
        "es",
        "in Spanish",
    ),
    (
        "tag",
        dict(type="string", default="all", description="Filter on a tag"),
        "rose",
        "with tag 'rose'",
    ),
    (
        "since",
        dict(
            type="string",
            default="2000-01-01",
            description="Only those on or after this date in YYYY-MM-DD",
        ),
        "2024-07-01",
        "from July 1, 2024 onward",
    ),
    (
        "min_score",
        dict(type="number", default=0.0, description="Minimum rating"),
        4.5,
        "rated at least 4.5",
    ),
    (
        "detailed",
        dict(type="boolean", default=True, description="Give full details"),
        False,
        "without full details",
    ),
    (
        "sort_by",
        dict(
            type="string",
            default="date",
            enum=["date", "rating", "title"],
            description="Sort field",
        ),
        "title",
        "sorted by title",
    ),
    (
        "country",
        dict(type="string", default="US", description="A two-letter country code"),
        "IE",
        "restricted to Ireland",
    ),
]


def suite(part):
    start = {"design": 0, "dev": 12, "hold": 24}[part]
    for i in range(start, start + 12):
        obj, key, stem, *_ = BOOK[i]
        for j in range(3):
            h = (5 * i + 3 * j + i // 12) % len(FIELDS)
            opt, schema, supplied, cue = FIELDS[h]
            code = (stem + str(i + 40)) if (i + j) % 2 else (817 + i * 19 + j)
            kind = "string" if isinstance(code, str) else "integer"
            prop = {key: dict(type=kind, description=f"The {obj} ID to use.")}
            for k in range([1, 3, 6][j]):
                field, spec, *_ = FIELDS[(h + k) % len(FIELDS)]
                prefix = ["", "Optional. ", ""][j]
                prop[field] = dict(spec, description=prefix + spec["description"])
            name = ["list_", "get_", "search_"][j] + obj.replace(" ", "_") + "_records"
            tool = dict(
                name=name,
                description=f"Look up archived records for a {obj}.",
                parameters=dict(type="object", properties=prop, required=[key]),
            )
            tools = [tool] + [signature(start + (i + k + 1) % 12) for k in range(j)]
            if j == 2:
                tools = tools[::-1]
            q = [
                f"Pull up the archived records of {obj} {code}",
                f"I need the records for {obj} with {key} ID {code}",
                f"Show me the {obj} records for '{code}'",
            ][j]
            for suffix, fields, question in (
                ("omit", {}, q),
                ("supply", {opt: supplied}, q + " " + cue),
                (
                    "default",
                    {opt: schema["default"]},
                    q + f" with {opt} explicitly set to {schema['default']}",
                ),
            ):
                call = request(name, **{key: code}, **fields)
                yield Case(
                    f"arg_{i}_{j}_{suffix}", suffix, [msg(question + ".")], tools, [call], obj
                )
