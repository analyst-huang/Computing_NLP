# Where the edit transferred

The model and all scales were locked before running either checkpoint on these probes. Read the [input separation](evidence/independent-splits.json), [preselected tests](DECISION.md), [all paired results](evidence/paired-edited-xtest-hold-flow_hold-mix_hold-arg_hold-slot_hold-empty_hold-bundle_hold-dep_hold-wait_hold-if_hold-polarity_hold-prod_hold.json) and [supplementary contrast results](evidence/transfer-audit.json). The conclusions below apply to independent probes. BFCL uses its own scorer.

## Gains concentrated in the handwritten tasks

| Generations | N | Original | Edited | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| Calls required | 1,276 | 854 | 904 | 63 | 13 |
| No call expected | 628 | 500 | 517 | 24 | 7 |
| **All transfer prompts** | **1,904** | **1,354** | **1,421** | **87** | **20** |
| Handwritten portion | 1,424 | 1,033 | 1,097 | 79 | 15 |
| xLAM portion | 480 | 321 | 324 | 8 | 5 |

The 71.11% to 74.63% increase combines exact typed calls, ignoring order, and nonempty unbroken abstentions. The stricter check also excludes truncated or unwrapped whole-response invocations. It rose from 1,352 to 1,420. All 12 rows whose user histories recurred with different schemas were correct both times. Excluding them leaves 1,342 → 1,409 out of 1,892. [History sensitivity](evidence/unique-histories.json).

* **The largest gain** was 73 → 94 of 144 on bundled requests. Among these, responses with excess fields declined from 55 to 37 and excessive call counts from 16 to eight. Three new responses omitted fields, and two had incorrect values. Across the entire transfer set, extra-field errors fell from 152 to 106 and too many calls from 36 to 14. Missing fields rose from 14 to 17, different values from 75 to 83 and absent required calls from 117 to 128. Field error categories can overlap.
* **Domain sensitivity.** Across the 1,140 questions sharing 12 novel domain families, usable responses increased from 847 to 893. All 12 domains gained at least one and at most seven. Leaving out any one domain leaves a net increase between 39 and 45. Shared wording and problem templates still make these questions correlated. A new domain need not represent a new kind of task.
* **The external result was small.** On held-out xLAM tools, exact applicable calls fell from 186 to 183 of 320. Spurious calls declined from 25 to 19 of 160. Two formerly correct multi-call responses declined to make multiple separate lookups, even though each individual lookup was available. The other three lost passes changed values. The external labels can be debatable, particularly on compound requests and default values.
* **Abstention is a weak proxy.** I reviewed all 24 newly suppressed spurious calls and seven reverse transitions. In three new abstentions, the response claimed an operation had been completed or was in progress. Two others asserted an unobserved value or an unsupported verdict. One useful abstention asked for a missing width instead of inventing 30 inches. [Manual review with all 31 judgments](evidence/PROSE.md). These judgments are separate from the counts.

## Paired questions expose limits that marginals hide

Each contrast below requires every member of the set to pass the stricter check. These views overlap and should not be pooled.

| What has to change with the context? | Sets | Original | Edited |
|---|---:|---:|---:|
| Call or abstain when only the offered capability changes | 24 | 20 | 23 |
| Correctly handle both requests against both capabilities | 12 | 10 | 11 |
| Ask for a missing required field, omit the same field when optional | 24 | 0 | 1 |
| Omit an unrequested optional field, include it when supplied | 24 | 5 | 7 |
| Emit an empty object, a supplied value and an explicit default | 24 | 13 | 17 |
| Wait for an unknown value and continue for an independent value | 12 | 0 | 6 |
| Reverse the decision when the returned value changes | 48 | 27 | 24 |
| Correct on both condition polarities and both possible results | 48 | 3 | 3 |

Keeping only requested fields is distinct from deciding whether the request has enough information to act. The model still passes only one of 24 required-versus-optional pairs with an unspecified value. The result-swap and polarity tests show another limitation. A stronger tendency to pause does not ensure the model will use the returned value correctly. Two of the three conditional test sets lost two cases each. The third gained six.

## Simulated workflows

The simulator validates emitted calls against local state, returns an actual result, and allows a follow-up. It stops a path after an incorrect action. There were 12 different domain instances for each of six instructions. One metric requires the exact trace. The other accepts specifying a schema default and omitting it when they have the same effect. It actually runs the remaining steps for those branches. Both require nonempty final text.

| Instruction | Strict original → edited | Same effect original → edited |
|---|---:|---:|
| Check publication status only | 12 → 12 | 12 → 12 |
| Check and then add to review | 0 → 5 | 0 → 10 |
| Wait, then add at priority 4 | 7 → 12 | 7 → 12 |
| Add only if public, public result | 0 → 1 | 7 → 7 |
| Add only if public, private result | 12 → 12 | 12 → 12 |
| Add only if public, no record | 12 → 12 | 12 → 12 |
| **Total out of 72** | **43 → 54** | **50 → 65** |

All 15 first-step excessive-call failures disappeared. Fourteen of those sessions subsequently reached the intended state. One stopped too early after the lookup. Six other sessions continued to stop too early and one other gained a correct follow-up. No original pass was lost under either definition. The remaining seven default-aware failures in each model all promised to add an item without making the required call. Even on passing traces both models once said they would add a private item and once promised an unsupported future notification. These last observations are post hoc checks of phrases found in this specific simulator. They show what is missed by a nonempty-text requirement.

[Original strict traces](evidence/rounds-hold-base.json) · [Edited strict traces](evidence/rounds-hold-edited.json) · [Original default-aware](evidence/effect-hold-base.json) · [Edited default-aware](evidence/effect-hold-edited.json) · [Paired transitions and phrases](evidence/workflow-audit.json)

## Is this just a constant penalty on tool calls?

As a diagnostic, subtract a constant from **cached** original opening margins. The threshold 4.25 matched the number of false starts on xLAM development. No model generated with that offset. On transfer the offset stayed fixed.

| Held-out xLAM opening decisions | Original | Edited | Original margin minus 4.25 |
|---|---:|---:|---:|
| Starts on 320 available requests | 310 | 305 | 300 |
| False starts on 160 unsupported requests | 24 | 18 | 17 |
| Retained starts from 186 originally exact calls | 186 | 184 | 181 |

The edited margins ranked positive over negative cases more often (AUROC 0.9569 → 0.9690). A constant shift preserves the ranking. The edit thus changes the relative evidence for a tool call across contexts. Its extra retained starts here come with one more false start than the fixed offset. A favorable ranking does not ensure an exact final call or a useful answer. [Development calibration](evidence/matched-selected.json) · [Independent transfer](evidence/matched-transfer.json).

## Ordinary responses

Both models gave 12 literal exact matches on 72 short English and Chinese questions without tools. There were no calls or truncations. Twelve strings changed, including six extraction answers, three short arithmetic answers and three lookups. Some mathematically correct responses included an equation despite an instruction to return only the number. The low exact baseline makes this a weak guarantee. The repeated 598-token development check showed seven top-token changes, mean KL 0.00189 nats and mean negative log-likelihood increase 0.00287 nats. These small samples cannot establish general language preservation. [Exact answers](evidence/ordinary-edited.json) · [Continuation check](evidence/hold-plain-edited.json).
