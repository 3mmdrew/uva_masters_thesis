# Link provenance codebook

Frozen 2026-10-26 before any gold link was coded. Classifies every link of the three
expert references (`data/gold/<id>.json`) by whether, and how, the text the model receives
(`data/inputs/<id>.txt`, the exact document pasted into the prompt) states it. The model never sees figures
(replaced by their captions), most equations (replaced by `[equation]`), supplements or paper appendices,
and Rule 1 of the prompt forbids links from general knowledge. Provenance therefore separates "the model
missed what it was given" from "the input never contained it". Coding is from the input text and the gold
file only, never from model outputs, recurrence or scores.

## Tiers

| Tier | Meaning | Decisive test |
| :--- | :--- | :--- |
| A1 | Direction and sign stated in words | One passage names cause and effect with a direction word ("increases", "decreases", "reduces", "leads to more", "lowers") or an equivalent ("positive association" in a stated causal direction) |
| A2 | Direction stated; sign given by a stated functional form, a printed table sign, or an equation that survived conversion | "X is the average/ratio/sum of Y and Z", a table cell with a sign or a signed coefficient in a stated causal direction, a surviving equation whose monotonicity is readable |
| B1 | Direction stated; sign derivable only by loop parity from a stated loop type | The passage names the link and calls the loop it closes reinforcing or balancing, and every other link of that loop is A1 or A2 |
| B2 | Direction stated; sign not derivable from the input | "affects", "influences", "contributing factor to", "associated with" in a stated direction, undirected causal-discovery rows whose direction the text gives but whose sign it does not |
| C1 | Pair never stated as a pair | Both variables appear, but only in a grouped list ("frailty, functioning and availability contribute to ...") or in separate passages that never connect them |
| C2 | Not in the input | Stated only in a figure, a paper appendix or supplementary material |

Stated subset for signed scoring: A1, A2, B1. Unstated: B2, C1, C2.

## Rules

1. One tier per gold link; take the best-supported passage. A link stated in words anywhere in the input
   is A1 even if a figure also shows it.
2. Direction: the input must name which variable is the cause. An undirected row ("X and Y are linked")
   is directed only if another passage orients it.
3. Sign in words must be in the gold direction. A sentence stating the reverse direction does not sign the
   gold link (see traps).
4. A2 requires the functional form to be stated, not inferred from domain knowledge: "PAL is expressed as
   TDEE/BMR" signs BMR -> TDEE; "energy expenditure obviously depends on metabolism" would not.
5. B1 is used only when the loop's type is stated in the input and the remaining links of that loop are A1
   or A2, so the parity has exactly one unknown.
6. "Contributing factor" lists and "associated with" are B2 when the pair is named with the direction
   clear from the sentence, C1 when the pair is only implied by group membership.
7. Captions count as input text; the picture does not. A caption that lists links in words is text.
8. Every row carries the line number in the input file and a verbatim quote of at most one sentence (or
   the table row) that decides the tier.

## Traps (companion list, `provenance_traps.csv`)

Links the input states that are not in the gold, or that it states in the reverse of the gold direction.
A faithful extractor is penalised for producing them under any gold-based score. Recorded with the same
locator format and a `kind` of `reverse` (gold direction reversed in the text) or `rejected` (stated,
expert reference excludes it). Not exhaustive: only traps met while coding the gold links.

## Files

- `provenance.csv`: document, source, target, polarity, tier, line, quote, note.
- `provenance_traps.csv`: document, source, target, polarity, kind, line, quote.
## Amendment 2026-10-27 (after coding; no link recoded)

The text above is unchanged since the freeze. Its line "Stated subset for signed scoring: A1, A2, B1.
Unstated: B2, C1, C2" is superseded for scoring (2026-10-27): fidelity uses three classes,
sign stated (A1, A2, B1; signed match), direction stated (B2; pair-and-direction match) and not stated
(C1, C2; ignored). The planned independent re-coding of a 34-link sample was dropped: no second coder was
available. The coding is a single reader's; its reliability is not measured.
