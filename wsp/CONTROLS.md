# Which part helped?

The [four control programs](DECISION.md) were fixed with the primary before viewing BFCL scores. All controls were tested on the same 3,641 single-turn IDs. The additional independent transfer runs of those four controls were conducted after the primary analysis. No control was substituted for the primary. Each row below links to its paired evaluation against the unmodified weights.

| Weight program | Changed BF16 entries | Correct | Wins | Losses | Change, points | Paired 95% interval, points |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 2,786 | — | — | — | — |
| [Opening only](evidence/bfcl-single-base-vs-opening.json) | 249,700 | 2,801 | 50 | 35 | +0.41 | −0.08 to +0.91 |
| [Arguments only](evidence/bfcl-single-base-vs-arguments.json) | 423,730 | 2,771 | 24 | 39 | −0.41 | −0.85 to 0.00 |
| [Opening and arguments](evidence/bfcl-single-base-vs-no_sequence.json) | 673,430 | 2,789 | 70 | 67 | +0.08 | −0.52 to +0.71 |
| [Combined, including waiting](evidence/bfcl-single-base-vs-edited.json) | 677,550 | 2,782 | 61 | 65 | −0.11 | −0.71 to +0.49 |
| [Shuffled write vectors](evidence/bfcl-single-base-vs-random.json) | 677,226 | 2,777 | 18 | 27 | −0.25 | −0.60 to +0.11 |

## The opening program

The opening-only edit reached **76.93%**, versus 76.52% originally. The entire net gain came from avoiding irrelevant calls. There were 48 wins and three losses on irrelevance, two wins and 31 losses on structured calls, and one loss on live relevance. Its 15-case net improvement is modest relative to the 85 individual verdict shifts. The exact paired *p* is 0.128 and the cluster interval is −0.11 to +0.96 points. These are exploratory comparisons among multiple frozen programs. They do not establish a broad improvement.

This control left the waiting cell intact and changed only the [block-16 down projection](release/opening/recipe.json). Applying the stricter format and truncation check still yields 2,774 → 2,786, a net gain of 12. The weighted contribution of the three measured single-turn components increased by 0.122 points. Multi-turn, memory and search results for this control are unavailable.

## The field and waiting programs

The argument-only intervention improved independent transfer by 43 while regressing on BFCL single-turn by 15. Pure field removal alone accounts for 13 gains and 18 losses on BFCL. Eight other losses changed values without changing the keys. The projection that protects an explicitly requested field **on average** does not ensure the same behavior on every prompt.

Adding the field edits to the opening edit produced 26 gains and 38 losses. The interaction on correct counts was +3, computed as 2,789 − 2,801 − 2,771 + 2,786. Thirteen IDs contributed +1, ten contributed −1 and all others contributed zero. Thresholding a continuous signal can itself create a non-additive count.

[Adding the waiting cell](evidence/bfcl-single-no_sequence-vs-edited.json) yielded 14 gains and 21 losses, a net change of −7. On the 440 parallel cases the conditional change was four wins and four losses. The parallel decline in the combined program was already present before the waiting cell was inserted. The conditional comparison includes deleting the original unit and overwriting one overlapping opening column. See the [overlap tests](JOURNAL.md) before attributing every difference to waiting.

## A direction control

A fixed permutation of the residual coordinates preserved the nominal vector lengths, input reads and relative angles of the writes. After rounding, the combined Frobenius norm of all four tensor differences was 4.2861 for the primary and 4.2841 for the permutation. Both [actual support](evidence/geometry-edited.json) and [control support](evidence/geometry-random.json) were checked on CPU and CUDA.

The real writes and the shuffled writes disagreed on 143 BFCL verdicts. There were 74 wins and 69 losses for the real writes. Relative to shuffling, the real program gained 46 on irrelevance, lost 40 on structured calls and lost one on live relevance. The directions clearly matter to which tasks are solved. Their aggregate advantage is uncertain. There is only one random permutation.

[All paired effects](evidence/effects.json) · [Binary labels by intervention](evidence/effects.csv) · [Implementation](effects.py)

## Independent comparison across the same checkpoints

| Program | Transfer / 1,904 | xLAM / 480 | False calls / 628 | Missed calls / 1,276 | Excess calls | Strict sessions / 72 | Same effect / 72 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1,354 | 321 | 128 | 117 | 36 | 43 | 50 |
| Opening | 1,360 | 324 | 107 | 136 | 36 | 43 | 51 |
| Arguments | 1,397 | 322 | 125 | 117 | 39 | 43 | 50 |
| Opening and arguments | 1,403 | 324 | 106 | 136 | 39 | 43 | 51 |
| Combined | 1,421 | 324 | 111 | 128 | 14 | 54 | 65 |
| Shuffled | 1,347 | 317 | 136 | 113 | 37 | 42 | 50 |

The transfer column includes the xLAM portion. A false call uses a tool when no call is expected. An excess-call error emits more than the requested number on a prompt requiring at least one call. The session columns refer to separate interactive tests.

The opening-only model reduced false calls by 21 and missed 19 more required calls. Its count of excessive calls stayed at 36. Adding the waiting cell to the two other mechanisms reduced excessive calls from 39 to 14 and improved interactive sessions by 11 strict and 14 default-aware, with no losses on either definition. This supports a role in sequencing. It also shows why a workflow gain can coexist with a small or negative single-turn change.

On the optional-field triplets requiring a correct empty object, a supplied value and an explicit default, the argument-only control passed 21/24, up from 13. The combined edit passed 17. On the stricter dependent-versus-independent call pairs only the combined intervention passed any sets (6/12). These are useful distinctions between the interventions. None of the variants solved the full set.

[Post hoc transfer ablations](evidence/transfer-controls.json) · [Transfer evaluation](TRANSFER.md) · [Independent control replay](transfer_controls.py)
