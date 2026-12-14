# What changed inside the model?

The [weight construction](METHOD.md) intervenes at three decisions in a tool call. These tests ask when the intervention has to be present, whether the later unmodified blocks matter, and where the mechanism can make an existing mistake worse. All three use independent development data. Only the ordinary saved models were used for BFCL generation.

## A small write can grow downstream

![Opening margin components by block on xLAM development](figures/propagation.png)

At the first output position, compare the logit for opening a tool call with the highest competing logit. A positive change favors a call. For 19 xLAM development requests on which the original model opened an unsupported call in this probe, the average logit change was **−4.68**. With the original competitor and final normalization fixed, the part accumulated through block 16 was +0.005. It was −0.28 through block 20, −0.78 through block 23, −2.10 through block 26 and −3.93 through the last block. The remaining difference comes from the final normalization, BF16 arithmetic and changes in the competitor.

The pattern is conditional. The 377 applicable requests on which the original model opened a call had an average change of **+0.22**, with two switches away from a call. For seven applicable requests on which it already failed to open, the mean change was **−11.10**. Those seven remained missed starts. The edit can amplify a mistaken internal assessment of applicability. The average shift of +0.015 across all applicable requests hides this split. An opening is only one token. Some completions call a tool after prose.

[Residual decomposition](evidence/propagation-edited.json) · [Source](propagation.py) · [Vector figure](figures/propagation.svg)

## At which position does the edit help?

Using the same token sequence in every arm, run the prefix up to the penultimate input token and save its key/value cache. Cross the model used to **build the cache** with the one used to **read the last input token**. The position being predicted is never fed back. The four cells below count correct next-token decisions. For unsupported requests any first token other than the opening tag qualifies here. Later calls, empty replies and unsupported statements must be checked separately.

| Decision | Prompts or positions | Original | Last token only | Earlier prefix only | Both |
|---|---:|---:|---:|---:|---:|
| Avoid a false opening, xLAM | 192 | 174 | 178 | 176 | 179 |
| Open an available tool, xLAM | 384 | 377 | 377 | 377 | 375 |
| Empty object when no field was specified | 24 | 7 | 22 | 8 | 22 |
| Nonempty object when a field was specified | 48 | 48 | 48 | 48 | 48 |
| End a field list, bundled requests | 156 | 102 | 129 | 102 | 127 |
| Keep another field, bundled requests | 204 | 200 | 199 | 200 | 199 |
| End the response to wait for a needed result | 12 | 0 | 9 | 0 | 9 |
| Continue with another independent call | 36 | 36 | 36 | 36 | 36 |

For the dependent calls, the mean stop margin moved from −11.76 to +3.75 with only the last token edited. Editing the earlier prefix alone moved it to −11.12. The full effect was +4.32. This localizes most of the benefit to the computation **at the closing tag**. For avoiding an unsupported call on xLAM, both earlier context and the last token contributed. Neither single intervention lost a valid opening in aggregate, yet the combined intervention lost two. Prefix effects are not always helpful.

[All 6,479 decision positions](evidence/sites-edited.json) · [Source](sites.py)

## Do unchanged blocks have to respond?

The earlier decomposition prompted this [supplementary experiment](POSTLOCK.md). Hold the prefix cache fixed to the original model. On the last token, replace the output of selected attention or MLP sublayers with the original output at the same site, before residual addition. This prevents those sublayers from adjusting their writes to the edit. All other computations use the edited model normally. The window covers the seven blocks **after** the last weight change. Another arm isolates only the final block. Both original and edited logits were reproduced bit for bit before or after installing these temporary diagnostic hooks.

| Correct decisions | N | Original | Edited | Hold attention 21–27 | Hold MLPs 21–27 | Hold both 21–27 | Hold both at 27 only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Avoid a false opening, xLAM | 192 | 175 | 178 | 175 | 175 | 175 | 176 |
| Open an available tool, xLAM | 384 | 377 | 377 | 377 | 377 | 377 | 377 |
| Supply an empty object | 24 | 8 | 21 | 20 | 15 | 13 | 20 |
| End a field list, bundled requests | 156 | 104 | 129 | 127 | 116 | 109 | 126 |
| Wait for a needed result | 12 | 0 | 9 | 0 | 0 | 0 | 4 |
| Continue independently | 36 | 36 | 36 | 36 | 36 | 36 | 36 |

* **Waiting.** The mean improvement of +15.29 logits fell to +6.19 when late attention was held fixed, +6.21 when late MLP updates were held fixed, and +1.45 when both were fixed. Either single intervention erased all nine recovered stops. Holding only block 27 fixed left four. The new cell appears to provide a signal that the existing model has to act on.
* **Empty objects.** Of a +5.68 mean margin improvement, +2.55 survived both clamps. Five additional positions still chose the correct token. The argument write has a larger direct component on this test.
* **Abstention.** The +3.10 shift toward abstaining fell to +0.26 under both clamps. On seven previously missed valid openings the shift away from calling also shrank, from 8.70 to 0.37 logits. The same late computation can amplify benefits and losses.

These interventions measure dependence on the collective response of a group of sublayers within this controlled computation. They do not identify a unique circuit, assign independent shares to interacting paths, or prove the field and sequence edits are isolated. They can also produce internal states that do not occur in ordinary decoding.

The three experiments batch different collections of positions. Near ties in BF16, different batch shapes can change the winning token. For example the original xLAM negative panel had 19 false starts in the decomposition, 18 in the cache experiment and 17 in the clamp experiment. Comparisons **within** each table use identical batch layouts across interventions. The official evaluation uses the repository's original batching throughout.

[All 1,128 clamp decisions](evidence/late-path.json) · [Source](late_path.py) · [Supplementary checksums](evidence/supplement.sha256)
