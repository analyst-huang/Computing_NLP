# What happened on single-turn BFCL?

The [decision record](DECISION.md) fixed the primary endpoint before scoring. BFCL's original checker scored the complete 13-category run. [Paired counts](evidence/bfcl-single-base-vs-edited.json) · [Per-ID structural audit](evidence/bfcl-single-base-vs-edited.csv) · [Scoring and analysis](benchmark.py)

## Primary comparison

| Cases | Original correct | Edited correct | Wins | Losses | Change, points |
|---|---:|---:|---:|---:|---:|
| Required function calls, AST | 1,865 / 2,501 | 1,824 / 2,501 | 19 | 60 | −1.64 |
| Irrelevant requests | 908 / 1,124 | 946 / 1,124 | 42 | 4 | +3.38 |
| Live relevance | 13 / 16 | 12 / 16 | 0 | 1 | −6.25 |
| **All single-turn** | **2,786 / 3,641** | **2,782 / 3,641** | **61** | **65** | **−0.11** |

The primary change from **76.52% to 76.41%** is consistent with small gains or losses. The stratified paired bootstrap 95% interval is −0.71 to +0.49 percentage points. Resampling 2,226 clusters, including related live items sharing a function document within category, gives −0.73 to +0.52. The exact two-sided McNemar test gives *p* = 0.789. The two large groups move in opposite directions. The descriptive intervals are +2.22 to +4.54 on irrelevance and −2.36 to −0.96 on AST. Live relevance is particularly small.

Here AST means the benchmark's structural function-call checks including function names, multiplicity and argument constraints. A syntactically valid call can fail this check. The irrelevance checker looks for the absence of a decoded call. It cannot establish that the reply is useful or true.

## What changed in the outputs?

The model changed 891 of the 3,641 response strings. Of these, 126 changed the official verdict. The number of responses containing at least one decoded call fell from 2,652 to 2,576. The total number of decoded calls fell from 3,415 to 3,320. The number of argument fields fell from 8,954 to 8,458. The table groups **every change in correctness** by the accompanying change in the response. It does not assume a particular edit caused that change.

| Response change | Wins | Losses | Net |
|---|---:|---:|---:|
| Tagged call to ordinary text | 40 | 26 | +14 |
| Remove fields only, with retained typed values unchanged | 11 | 18 | −7 |
| Change values with the same names and keys | 5 | 9 | −4 |
| Change the number of calls, both responses well wrapped | 1 | 5 | −4 |
| Ordinary text to a tagged call | 1 | 1 | 0 |
| Partial tags, undecodable markers or unwrapped JSON involved | 3 | 6 | −3 |
| **Total** | **61** | **65** | **−4** |

* **Fewer calls.** Of 79 changes from a well-wrapped call to ordinary text, 40 corrected an irrelevant request. Of 26 lost passes, 25 came from AST tasks and one from live relevance. Thirteen stayed wrong. Fewer decoded calls can hide a failure in either direction.
* **Fewer fields.** There were 154 pure removals. Of those, 68 stayed correct, 57 stayed incorrect, 11 improved and 18 regressed. The scorer labeled 17 losses `missing_optional` and one `missing_required`. In this BFCL revision, a schema-optional field can still be necessary in an individual request. The checker reports `missing_optional` when the reference does not accept an omission. A rule that drops every default-looking value would be too broad.
* **Incomplete responses.** Two irrelevance gains came from an undecodable marker. Requiring nonempty ordinary text or a decoded response with matching tag counts, and rejecting truncations and unwrapped invocations, gives 2,774 → 2,769 overall. The clean irrelevance count still rose from 896 to 933. Truncations rose from four to seven, all on irrelevance. All three lost transitions from a valid call to a partially decoded response were in the non-live parallel category.

The exact direction varied by category. Live multiple lost 25 net passes, accounting for 13 of the dropped-call losses and 12 of the pure field-removal losses. The six net losses on non-live parallel included two fewer-call errors, three partially decoded outputs, one value change and one dropped call, offset by one field-removal gain. The concentrated gains in live irrelevance were 36 improvements and four regressions.

The official component formula treats non-live AST, live AST and irrelevance separately. Their respective changes were −1.125, −2.369 and +3.060 points. Each carries weight 0.1, so their combined change contributes **−0.043 points** to the weighted score before any multi-turn, memory or web-search terms. The complete single-turn count also includes live relevance. Its weight in this formula is zero.

## Fixed sample and batching sensitivity

The original [366-question run](evidence/bfcl-subset-base-vs-edited.json) gave 299/366 (81.69%) for the baseline and 298/366 (81.42%) for the edit. Five wins and six losses gave −0.27 points, with a paired 95% interval of −1.91 to +1.37. These questions are included in the 3,641. The fixed run is a separate execution under the original subset protocol.

The fresh baseline matched the repository's earlier response strings, prompt lengths, response lengths and truncation flags across all 3,641 full single-turn generations and all 366 subset generations. For the 366 questions shared by the two runs, changing batch membership within the existing protocols changed 24 original and 33 edited strings. No original verdict changed. One edited question passed only in the full run, two only in the subset run. The corresponding edited total on these IDs in the full run was 297. These paired differences show why it is important to keep batch composition fixed within a comparison and to report both overlapping protocols independently. [Replay and overlap audit](evidence/replay.json).
