# iran-sentiment

Sentiment analysis of US political messaging during the 2026 Iran war
(Feb 1 -- Nov 21, 2026). Tracks the Trump administration, MAGA
influencers (both pro- and anti-war), the opposition, media, and the
Pope Leo XIV / Vatican moral axis across X and Truth Social, from a
month before the Feb 28 strikes through the Apr 8 ceasefire, the June
Islamabad deal and its July collapse, the renewed strikes of
September, the hold before the Nov 3 midterms and the standoff after
them.

The data run to the Nov 22 pull: X broadcaster data from Feb 1 to
Nov 21 for every account, with the holes X's timeline endpoint left
filled from its full-archive search (see *Data collection*; keyword
searches are frozen at May 12); Trump's Truth Social feed from Apr 4 to
Nov 22, analysed to Nov 21; replies to ten tracked Trump posts, eight
from April to September and two from November. The war is cut into six
phases. The sixth, "midterms, standoff", runs from Nov 2 and stays open,
growing with each pull, until major strikes resume, a deal is signed or
Jan 2 (`docs/decisions.md`, 2026-11-22); it has its own section below
(*After the midterms*). The phase tables, both figures, the per-account
whole-war means and the replies are from the Nov 22 run; the corrected
reply figures were rerun on Nov 23 on a better census scorer (same
estimates, narrower intervals) and on Nov 25 with a correction that fits
its own slope (the largest moves are 0.9 points on a share and 0.007 on
a mean), and the split of who came back in November is from Nov 23. The
per-account CSV and the alternate topic definitions and scorers were
rerun on six phases on Nov 25 (*Robustness checks* says which claims that
changed). The whole-war tier table's point
estimates are pooled from the Nov 22 run's phase cells; its intervals and
RoBERTa column, and the contrasts between two later phases, are still the
Nov 3 run over Feb 1 -- Nov 1 and say so; the second rater, Opus 5.5, has
no label in the sixth phase. Nothing runs on a schedule.

**Definitions changed on 2026-11-02.** A war post is now one that Claude
Opus 5 classes as about the Iran war, read on every post, instead of one
a keyword pattern or a Haiku label flags: to Nov 22 that filter took in
1,595 X posts Opus puts off the Iran war and missed 1,625 that are on
it. Trump's feed is now scored by Opus 5 like the X accounts, and the
reply shares pool 9,071 random draws instead of 1,071
(`docs/decisions.md`, 2026-11-02); since Nov 22 they pool 11,344 on ten
posts.

## Findings

27,245 posts from 17 X/Twitter accounts across 6 political tiers plus
4 keyword searches (a public-sentiment proxy, Feb-May only), plus 108,409 Truth Social
replies to 10 Trump posts (three from the April escalation, five from
the May-September deal-and-collapse cycle, two from the November
standoff) and Trump's own Truth Social feed from Apr 4 to Nov 22 (6,019
posts). Posts and replies with no text
to judge (fewer than 3 characters once links and a leading "RT @x: " or
"RT: " are removed: 724 X posts, nearly all bare links, 2,303 of Trump's
posts, most of them images or videos with no caption, 7,028 replies) leave
every count, share and mean below. Retweets, ReTruths and quote posts
with no words of their own count as the account's own messaging (see
*Data collection*).
Every X post with text carries VADER (lexicon baseline), RoBERTa
(`cardiffnlp/twitter-roberta-base-sentiment-latest`, valence) and a
Claude Opus 5 stance score from -1.0 (anti-war) to +1.0 (pro-war), the
last obtained by relabelling every post through the Batch API after a
teacher check showed Haiku misreading the pro-war tier (see
*Stance-model experiments*). Those collected by Sep 18 also carry
a Claude Haiku 4.5 stance score. Trump's posts with text carry the same
Opus 5 stance score (all 3,716). Every post with text from the 17
accounts (24,753) and in his feed (3,716) carries an Opus 5 topic class
that decides whether it is about the Iran war (see *Sentiment
scoring*); the keyword-search posts have none. **Stance numbers below are
the Opus score**; Haiku and RoBERTa are shown to make their
miscalibrations visible.

### Tier divergence

![War-post stance by tier, weekly](docs/figures/tier_war_weekly_score_opus.png)

Weekly Opus stance of each tier's war posts, by the method of the table
below (posts with no text left out; a post is about the war when Opus's
topic class puts it on the Iran war), smoothed over a centred three-week
window weighted by posts. A week whose window holds fewer than 15 war
posts is left out, so a gap is thin data; a dot is a kept week with
neither neighbour kept. The opposition tier (one account, 52 war posts)
draws no line, and the religious tier (84) only two short stretches
before mid-April. Each panel sets one tier against the others in grey;
light rules mark the six phases. Generated Nov 22 (`visualize` writes it
as `tier_war_weekly_score_opus.png`); the last week, from Nov 16, holds
six days.

Pro-war MAGA stays between +0.46 and +0.64 and anti-war MAGA between
-0.73 and -0.45: the camps never meet. They are furthest apart in the
week of Feb 16 (1.36), with the week of Jul 27 (1.33) and the turn of
February and March (1.32) next, and closest in the
week of May 11 (0.96), with the weeks of May 4 (0.98) and Apr 20 (0.99)
next. The three September weeks are 1.11 to 1.19 apart, the three
October weeks kept 1.27, 1.29 and 1.19, and the three November weeks
1.20 to 1.22, so the camps do not draw closer late in the war. Anti-war
MAGA's step towards zero from late March to
late April is mostly a change in collection density, not in stance.
@RealAlexJones, the tier's least anti-war voice, has 20 to 25 posts a
week in February and March, where the archive fill gave him 5 per
35-hour window, and 175 to 396 a week in the three weeks from Mar 30,
which the April pulls read at 77% to 100% of X's count, so his weight
in the tier jumps. Without him the tier stays between -0.70 and -0.81 from
mid-February to mid-May. Pro-war MAGA's only gaps are the weeks of
Sep 28 and Oct 5, whose windows hold too few of its war posts (see
*Limitations*); the week of Oct 26, a gap until phase 6's posts reached
its window, reads +0.46, the tier's lowest week.

| Tier | Opus, war posts | 95% interval to Nov 1 | war share | Opus, all posts | Haiku, all (collected by Sep 18) | RoBERTa, all (to Nov 1) | n |
|------|-----------:|--:|--:|-----------:|-------------:|--------:|--:|
| maga_prowar | **+0.57** | [+0.55, +0.58] | 25% | **+0.251** | -0.043 | -0.212 | 6,582 |
| admin | +0.49 | [+0.47, +0.51] | 24% | +0.191 | +0.185 | +0.183 | 7,342 |
| media | +0.00 | [-0.01, +0.02] | 49% | -0.058 | -0.115 | -0.044 | 2,074 |
| search (public, Feb-May) | | | | -0.143 | -0.326 | -0.346 | 1,768 |
| maga_antiwar | -0.59 | [-0.61, -0.55] | 22% | -0.231 | -0.210 | -0.183 | 5,156 |
| religious_authority | -0.65 | [-0.71, -0.60] | 3% | -0.127 | -0.182 | **+0.311** | 3,091 |
| opposition | -0.91 | [-0.93, -0.89] | 11% | -0.197 | -0.392 | -0.320 | 456 |

Feb 1 to Nov 21, posts with text: each tier's phase cells pooled by their
post counts (`phases_x_tier_score_opus_opus.csv`, Nov 22, six phases). The
intervals and the RoBERTa column are the Nov 3 run's, over Feb 1 to
Nov 1: the phase files hold neither a whole-war interval nor RoBERTa.
Haiku stance was not run on the Nov 1 or Nov 22 pulls or on the posts the
archive fill added, so its column covers the 17,347 account posts with
text collected by Sep 18.

**Read the war-post column.** The stance prompt asks for a stance on the
Iran war for every post, so Opus also scores "Deport them!", "Amen" and
"THANK YOU, PRESIDENT TRUMP!" (all pro-war, from who wrote them). Most
posts are not about the war, so an all-post average is mostly those
projected scores, and it moves whenever a camp posts more or less about
the war. The war-post column keeps only posts about the war (those
Opus's topic class puts on the Iran war, see *Robustness checks*); its
95% intervals come from an account-day block bootstrap.

On the war itself, the two MAGA camps are **about 1.2 points apart** on
a two-point scale (+1.16 through Nov 21; +1.15 [+1.12, +1.19] to Nov 1),
not the 0.48 the all-post averages show. The pro-war influencers are more
hawkish than the administration (+0.57 vs +0.49; a gap of +0.08 [+0.06,
+0.11] to Nov 1, with intervals apart under every topic definition, and
of +0.08 to +0.11 through Nov 21 under the four, on point estimates).
That is the whole war: in the standoff alone it depends on the definition
(*After the midterms*). Anti-war MAGA (-0.59) sits a little short of the
Vatican tier (-0.65; the gap, +0.07, is slightly smaller than to Nov 1,
where +0.07 [+0.00, +0.13] only just cleared zero, and under the other
three topic definitions did not) and well short of Sanders (-0.91).

### The pro-war tier was mislabelled, twice

Over all their posts, both cheap scorers put Mark Levin and Laura Loomer
on the anti-war side of zero. RoBERTa does it because their posts are
vicious in tone; Haiku does it for the same reason in weaker form,
scoring Levin's attacks on "Qatarlson" and "genocidal regimes" at -0.85
where Opus reads them as +0.60. On every post Haiku scored (those
collected by Sep 18) the two teachers agree far better everywhere
else than on this tier: 0.38 Pearson and 21%
opposite-sign labels on `maga_prowar`, against 0.63 to 0.89 and at most 5.3%
flips on admin, anti-war MAGA and religious posts. Corrected, over those
posts @marklevinshow is +0.296 and @LauraLoomer +0.165; on their war
posts they are +0.58 and +0.53, where Haiku has +0.17 and +0.13. The
pro-war influencers are hawks, full stop.

### The religious sign flip

RoBERTa reads the Vatican tier as the *most positive* tier in the
dataset (+0.311 over all 2,912 posts, Feb 1 -- Nov 1 in the Nov 3 run)
because faith-based language ("peace",
"mercy", "dialogue") is lexically positive. Most of that comes from the
2,828 posts not about the war, where a warm tone is no error. The tier
has only 84 war posts by Opus's topic class (53 of them @VaticanNews's),
none of them in the standoff; 226 of the 302 that the keyword-or-Haiku
filter counts through Nov 21 are, to Opus, not about the Iran war. On
the 84, RoBERTa sits a little below zero (-0.07) where Opus puts them at -0.65, and 36 of them (43%) read
positive to RoBERTa and anti-war to Opus. @Pontifex is -0.275 over all
posts and **-0.84 [-0.88, -0.78] on his 16 war posts, between
@SenSanders (-0.91) and @mtgreenee (-0.76)** and measurably apart from
both (+0.07 [+0.02, +0.13] from Sanders, -0.08 [-0.13, -0.02] from
Greene; intervals and both contrasts from the Nov 3 run). The
keyword-or-Haiku filter gives him 80 war posts and the strict Haiku
topic labels 4. Of the 2,912 religious-tier posts to Nov 1, Opus
labelled none pro-war; Haiku, which scored those collected by
Sep 18, gave eight a positive score (up to +0.75, the USCCB post below).
This tier is the reason the project moved to LLM stance scoring in the
first place.

### Who the hawks actually are

War posts only, Feb 1 -- Nov 21 (the heatmap's last column):
@marklevinshow (+0.58) and @PeteHegseth (+0.57) are the most pro-war
accounts, then @POTUS and @LauraLoomer (+0.53 each), @WhiteHouse (+0.51)
and @StateDept (+0.46); @SecRubio (+0.28) and @VP (+0.26) are the
administration's mildest voices. At the other end: @SenSanders (-0.91),
@Pontifex (-0.84), @RealCandaceO and @TuckerCarlson (-0.77 each) and
@mtgreenee (-0.76). @RealAlexJones (-0.49) is the least anti-war of the
anti-war MAGA voices and @BarakRavid (+0.00) is neutral. @POTUS's war
posts are all retweets (179 of 179) and @PeteHegseth's nearly all (559
of 607): reposting counts as messaging here (see *Data collection*).

### Nine months: the administration went quiet more than it went soft

Opus stance of war posts by tier and phase, with the share of each
tier's posts that were about the war (keyword searches excluded; they
end May 12). The fifth phase, the midterm hold, runs from the day after
the September pull to Nov 1: no US strikes on Iran since early
September, and on Oct 8 Trump said there would be no attack before the
Nov 3 midterms, with the blockade and sanctions kept (`config/timeline.py`).
The sixth, from Nov 2, is open and thin; it is read in *After the
midterms*, below.

| Tier | Feb 1 -- Apr 21<br>strikes, ceasefire | Apr 22 -- Jun 17<br>talks, MOU | Jun 18 -- Aug 17<br>collapse, blockade | Aug 18 -- Sep 18<br>expiry, strikes | Sep 19 -- Nov 1<br>midterm hold | Nov 2 -- Nov 21<br>midterms, standoff |
|---|--:|--:|--:|--:|--:|--:|
| admin | +0.51 (40%) | +0.45 (26%) | +0.46 (15%) | +0.53 (8%) | +0.43 (9%) | +0.48 (10%) |
| maga_prowar | +0.59 (31%) | +0.49 (18%) | +0.55 (21%) | +0.57 (11%) | +0.57 (12%) | +0.52 (32%) |
| media | -0.00 (61%) | +0.00 (46%) | +0.01 (45%) | +0.02 (29%) | +0.01 (30%) | +0.03 (31%) |
| religious_authority | -0.66 (6%) | -0.51 (2%) | -0.81 (1%) | -0.60 (1%) | -0.60 (0%) | none (0%) |
| maga_antiwar | -0.58 (29%) | -0.52 (17%) | -0.66 (18%) | -0.58 (15%) | -0.65 (13%) | -0.69 (27%) |
| opposition | -0.89 (17%) | -0.93 (6%) | -0.90 (12%) | -0.92 (11%) | -0.94 (12%) | -0.93 (7%) |

(`python -m src.cli phases`, Nov 22; intervals in
`data/processed/phases_x_tier_score_opus_opus.csv`.) The religious cells
rest on 62, 11, 8, 2, 1 and 0 war posts, the opposition's sixth on 2.
The cells, the contrasts with the strike phase and the gaps quoted in
this section are the six-phase runs' (Nov 22 under the Opus class, Nov 25
under the other topic definitions). Contrasts between two later phases,
and figures without @SecRubio, are in no CSV and are still the Nov 3
run's; on X the six-phase runs give the same point estimates and move
interval ends by at most 0.02, as the account-day bootstrap now resamples
each account's days over six phases.

**Read changes between columns with one caveat: the heavy accounts are
not sampled at one density.** From Sep 19, 11 accounts keep the newest
5 posts of every 35-hour window, and the Nov 3 archive fill put every
stretch since Feb 1 that the timeline had missed on the same grid (see
*Data collection*). The stretches the timeline did return keep the
density they were read at: the accounts already in the data in February
and March were read almost whole then (@marklevinshow 99% of X's own
count), the April pulls read @RealAlexJones and @BarakRavid at close to
three-quarters of it, and from May 10 to Sep 18 every 14-day slice that
hit its cap kept only its newest posts (for the heaviest, the last day
or two, with the fill's 5 a window over the rest of the fortnight).
`phases` weights every post the same, so a cell leans on its densest
stretch: @marklevinshow is 78% of pro-war MAGA's strike-phase posts and
86% of its war posts there, @RealAlexJones 51% and 65% of anti-war
MAGA's. A change from one column to another mixes these shifts
in density with real change, for the sampled accounts and for their
tiers. The 6 accounts read whole (@SenSanders, @mtgreenee,
@TuckerCarlson, @SecRubio, @Pontifex, @USCCB) are unaffected themselves,
but weigh more in their tiers where the others are sampled thinly.
Phases 5 and 6 are read at the 35-hour design throughout. Since Nov 22
`phases --weights design|volume` reweights the sampled accounts' posts
by window, to the design's density or to X's own hourly counts, beside
the raw tables, which stay the record (`docs/decisions.md`, 2026-11-22).

- **The administration's all-post average fell from +0.26 to +0.11,
  about four-fifths of it because it stopped posting about the war.**
  War posts went from 40% of its output to 8% in September and 9% in
  the midterm hold. Splitting the -0.15 change from the strike phase
  to the midterm hold: -0.12 [-0.15, -0.10] is the smaller war share,
  -0.02 [-0.04, +0.00] is softer war posts, -0.02 [-0.03, +0.00] is
  drift in its other posts. How much of it is volume depends on the
  topic definition: the share part is 78% of the change under the Opus
  class, 63% under the strict labels, 47% under the keyword-or-Haiku
  filter and 34% under the keyword pattern (smaller there than the
  other-post drift, -0.05 and -0.06), and the softer war posts are
  12%, 9%, 28% and 26% of it. Its war posts softened a little after
  the strike phase (+0.51 to +0.45 in the talks and +0.46 in the
  collapse, -0.06 [-0.11, -0.01] and -0.06 [-0.11, -0.00], both only
  just significant; into the collapse -0.14 to -0.15 under the other
  three topic definitions). September's +0.53 is back at the
  strike-phase level (+0.02 [-0.05, +0.08] from it) and measurably, if
  barely, above the collapse: +0.07 [+0.00, +0.13] (+0.12 [+0.00,
  +0.24] under the strict labels, -0.03 [-0.15, +0.07] from the strike
  phase; the keyword pattern and the keyword-or-Haiku filter do not
  separate the two, and show no rebound: September is -0.14 [-0.23,
  -0.04] and -0.13 [-0.23, -0.03] from the strike phase, and every
  later phase is measurably below it). 57 of those 69 September war
  posts are retweets. @StateDept shows the first effect: war posts
  fell from 60% of its output in the strike phase to 5% (six posts) in
  September and 7% (nine) in the midterm hold, while those it did make
  held at +0.43 to +0.48 through September (+0.38 on the nine).
- **In the midterm hold the administration's war posts were the lowest
  of the war by a hair, and not measurably below any earlier phase.**
  They averaged +0.43 [+0.35, +0.51] on 68 war posts (44 of them
  retweets), against +0.45 in the talks and +0.46 in the collapse
  (under the keyword definition +0.26 against the collapse's +0.35,
  the lowest of the first five phases; the standoff's +0.19 is lower
  still there, though not under the Opus class). Against the strike
  phase that is -0.08 [-0.16, +0.00], not significant, where the
  keyword definition and the keyword-or-Haiku filter find a drop
  (-0.23 [-0.33, -0.13] and -0.22 [-0.32, -0.12]); against September
  it is -0.09 [-0.19, +0.00], and against the collapse -0.02 [-0.11,
  +0.06]. Under the strict labels, on 20 war posts, the cell is +0.50,
  above the collapse's +0.44, and its change from the strike phase,
  -0.10 [-0.22, +0.03], is not significant either. 10 of the 68 are
  from @WhiteHouse, and 8 from @SecRubio, read whole and the
  administration's mildest voice, against 32 of 1,003 in the strike
  phase (the caveat above). Without him the cell is +0.47 [+0.40,
  +0.54], above the collapse's +0.46 without him, and its change from
  the strike phase, -0.05 [-0.13, +0.03], is not significant.
- **The pro-war influencers pulled back less.** Their war share fell
  from 31% to 11% by September and 12% in the midterm hold (13% to 4%
  and 4% under the strict labels), but the administration's fell further
  from a higher base. That is why their all-post average overtakes the
  administration's from the collapse phase on: volume, not a widening
  gap on the war itself. Their war posts dipped in the talks (+0.59 to
  +0.49, -0.09 [-0.14, -0.06]) and then held: from the strike phase to
  September the change is -0.01 [-0.07, +0.05], and the
  administration's over the same span +0.02 [-0.05, +0.08]. Under the
  strict labels pro-war MAGA's change is not significant either (-0.09
  [-0.22, +0.05] to September, -0.05 [-0.22, +0.11] to the midterm
  hold). The keyword-or-Haiku filter and the keyword pattern have both
  easing by September (-0.13 each under the filter, -0.13 and -0.14
  under the pattern, all significant), and pro-war MAGA measurably below
  the strike phase in every phase through the midterm hold (-0.11
  [-0.21, -0.03] there under the filter, -0.12 [-0.22, -0.03] under the
  pattern); the off-topic posts they take in, a growing share up to the
  hold, score milder (see *Robustness checks*).
- **Pro-war MAGA stayed above the administration in the midterm hold.**
  Its war posts held at +0.57 [+0.50, +0.65] (+0.00 [-0.09, +0.10] from
  September), +0.14 [+0.03, +0.25] above the administration's (keyword
  +0.20 [+0.06, +0.31]; without @SecRubio +0.10 [+0.00, +0.21]). Under
  the strict labels, on 12 and 20 war posts, the gap is +0.14 [-0.07,
  +0.34] and not significant. Both of its accounts are sampled, so this
  cell is the 35-hour design's (68 account-days).
- **Anti-war MAGA hardened after the talks and did not measurably ease
  again; the rest of the anti-war side held.** Anti-war MAGA's war posts
  were mildest in the talks (-0.52) and hardest in the collapse (-0.66),
  -0.13 [-0.21, -0.04] from the talks. September's -0.58 [-0.69, -0.45]
  is +0.08 [-0.04, +0.21] from the collapse, not significant (the
  keyword definition and the keyword-or-Haiku filter find +0.15, both
  significant; strict +0.03 [-0.14, +0.19]), and level with the strike
  phase (+0.00 [-0.11, +0.14]). In the midterm hold they were at -0.65
  [-0.72, -0.57], level with the collapse (+0.01 [-0.09, +0.10]) and
  harder than in the talks (-0.13 [-0.22, -0.02]): the collapse and the
  midterm hold are tied for the hardest of the first five phases (-0.658
  and -0.653; under the strict labels the midterm hold is the harder,
  -0.655 against -0.628), and the open sixth is harder still on a thin
  sample (-0.690, *After the midterms*). Who was posting changed too: @RealAlexJones, the least
  anti-war of the four, wrote 45 of the tier's 65 September war posts
  (25 of 54 in the midterm hold) while @RealCandaceO's war share fell
  from 19% to 3% (1% in the midterm hold). Jones's own war posts also
  moved (-0.44 in the talks, -0.58 in the collapse, -0.51 in September,
  -0.55 in the midterm hold), and how much of September's milder reading is composition is
  not established. The religious tier has 62 war posts in the strike
  phase (-0.66) and only 11, 8, 2 and 1 in the four phases after it (none
  in the sixth), too few to read a level from. It talked about the war less (6% of its posts in
  the strike phase, 1% by September), but that is the smaller part of
  its all-post "softening" (+0.08 [+0.04, +0.12] from the strike phase
  to the midterm hold, of which +0.03 [+0.02, +0.04] is the share and
  +0.05 [+0.01, +0.08] drift in its other posts). @SenSanders did not
  ease: his war posts went from -0.89 in the strike phase to -0.94 in
  the midterm hold, -0.05 [-0.11, -0.01].
- **Media stayed near zero.** @BarakRavid's war posts are within 0.02 of
  zero in each of the first five phases (within 0.07 under every other
  topic definition), and +0.03 on 20 in the sixth.

### After the midterms: the MAGA camps went back to the war

The sixth phase, "midterms, standoff", runs from Nov 2 to Nov 21 so far.
It stays open until major US or Israeli strikes resume, a deal is
signed, or Jan 2, before the new Congress sits, whichever comes first;
the rule was fixed before its data were read (`docs/decisions.md`,
2026-11-22). So far it has had neither: limited "defensive" US strikes
on Qeshm (Nov 2 and Nov 17), Iranian drone and missile attacks on
Bahrain, a tighter blockade, and on Nov 19 Trump putting a strike
decision off to the new year (`config/timeline.py`).

| Tier | posts with text | war share, hold -> standoff | war posts, hold -> standoff | war-post stance, midterm hold | war-post stance, standoff |
|---|--:|--:|--:|--:|--:|
| maga_prowar | 128 | 12% -> **32%** | 35 -> 41 | +0.57 [+0.50, +0.65] | +0.52 [+0.44, +0.62] |
| maga_antiwar | 165 | 13% -> **27%** | 54 -> 44 | -0.65 [-0.72, -0.57] | -0.69 [-0.74, -0.62] |
| admin | 309 | 9% -> 10% | 68 -> 31 | +0.43 [+0.35, +0.51] | +0.48 [+0.34, +0.59] |
| media | 64 | 30% -> 31% | 45 -> 20 | +0.01 [-0.03, +0.05] | +0.03 [-0.09, +0.11] |
| opposition | 30 | 12% -> 7% | 10 -> 2 | -0.94 [-0.97, -0.92] | -0.93 (2 posts) |
| religious_authority | 179 | 0% -> 0% | 1 -> 0 | -0.60 (1 post) | none |
| Trump (Truth Social) | 396 | 4% -> 3% | 32 -> 13 | +0.40 [+0.27, +0.51] | +0.43 [-0.01, +0.73] |

(`phases` and `phases --source trump`, Nov 22; posts with text in the
standoff. The hold ran 44 days, the standoff 20 so far.)

- **The MAGA camps went back to the war.** Pro-war MAGA's war share went
  from 12% in the midterm hold to 32%, anti-war MAGA's from 13% to 27%:
  back at the strike phase's level (31% and 29%) after four phases
  between 11% and 21%. Both camps' sampled accounts are read at the same
  35-hour design in both phases, so this is not a change in collection
  density. It is spread across the camps' accounts: @marklevinshow has 26
  war posts among his 64 posts with text, @LauraLoomer 15 of 64,
  @RealAlexJones 19 of 65 and @mtgreenee 15 of 60.
- **Neither camp moved far, and the gap held.** Pro-war MAGA's war posts
  read +0.52 and anti-war MAGA's -0.69, the hardest point estimate of any
  phase (-0.11 [-0.18, -0.02] from the strike phase; pro-war MAGA's
  change from it, -0.07 [-0.16, +0.04], is not significant). The war-post
  gap between the camps is +1.21 [+1.11, +1.32], against +1.23 [+1.11,
  +1.33] in the midterm hold. Pro-war MAGA's lower reading is
  @marklevinshow's: +0.45 on 26 war posts, his mildest phase, while
  @LauraLoomer is at +0.64 on 15.
- **The administration and Trump stayed quiet.** The administration's war
  share barely moved (9% to 10%: 31 war posts, 14 of them retweets), at
  +0.48 [+0.34, +0.59], -0.03 [-0.18, +0.08] from the strike phase;
  @WhiteHouse is at +0.54 on 8, @StateDept +0.36 on 9 and @PeteHegseth
  +0.59 on 7, and @POTUS, @SecRubio and @VP have under 5 each. Trump's
  own feed went from 4% to 3% war posts (13 of 396) at +0.43 [-0.01,
  +0.73], too few to read a level from. Pro-war MAGA's lead over the
  administration's war posts, +0.14 [+0.03, +0.25] in the midterm hold,
  is +0.04 [-0.10, +0.21] in the standoff: no longer measurable under
  the Opus class, though the two keyword-based definitions put it at
  +0.28 (two bullets down).
- **The religious tier said nothing about the war**: 179 posts with text
  from @Pontifex, @VaticanNews and @USCCB and not one war post. @SenSanders
  wrote 2 of his 30 about it (-0.93), and @BarakRavid stays at zero.
- **What the other topic definitions change** (Nov 25). The camps'
  return to the war holds under all four: pro-war MAGA's war share goes
  from 13% to 27% under the keyword-or-Haiku filter, 13% to 26% under
  the keyword pattern and 4% to 16% under the strict labels, and
  anti-war MAGA's from 20% to 30%, 20% to 30% and 6% to 15% (its two
  intervals are apart under the Opus class and the strict labels and
  overlap under the other two). So does the camps' gap (+1.08 [+0.95,
  +1.23], +1.08 [+0.93, +1.23] and +1.28 [+1.10, +1.45]). Anti-war
  MAGA's point estimate is the hardest of any phase under all four
  (-0.61, -0.61 and -0.70 under these three), but by only 0.01 over the
  collapse under the first two, and it is measurably below the strike
  phase only under the Opus class and the strict labels (-0.11 [-0.18,
  -0.02] and -0.16 [-0.26, -0.03]; -0.06 [-0.16, +0.07] under the other
  two). **The administration's cell does not hold.** Its +0.48 becomes
  +0.19 [+0.05, +0.33] on 35 war posts under the keyword-or-Haiku filter
  and +0.19 [+0.04, +0.33] on 34 under the keyword pattern, its lowest
  of the war and -0.31 [-0.46, -0.17] and -0.31 [-0.46, -0.16] from the
  strike phase; under the strict labels it is +0.595 [+0.48, +0.75] on
  10, no change (-0.00 [-0.12, +0.16]). Its war share goes from 7% to
  11%, 6% to 11% and 3% to 3%. Pro-war MAGA's lead over it moves with
  it: +0.28 [+0.11, +0.46], +0.28 [+0.09, +0.47] and -0.015 [-0.22,
  +0.18]. The two definitions that read the administration low are close
  to one test: the filter contains the pattern, which gives 34 of its 35
  posts, and the off-topic posts both take in, milder on average
  (*Robustness checks*), pull their administration cell down. On the stance-topic prompt's own
  score, over the same Opus war posts, the lead is +0.17 [+0.05, +0.31]
  and pro-war MAGA's +0.705 is level with the strike phase (-0.00
  [-0.06, +0.06]), so its lower reading above does not show on that
  score.
- **Window weights do not change the picture.** Design weights nearly
  equal raw in phases 5 and 6, both read at 5 posts a 35-hour window
  (media's phase-6 cell moves by under 0.01). Weighted to
  X's own hourly counts (`phases --weights volume`), the war shares rise
  the same way (anti-war MAGA 16% to 31%, pro-war MAGA 11% to 26%, the
  administration 9% to 12%), the camps' war posts read -0.55 to -0.62 and
  +0.56 to +0.52, and their gap is +1.11 [+0.93, +1.26] in the hold and
  +1.14 [+1.01, +1.27] in the standoff. Under volume weights
  @RealAlexJones carries 93% of anti-war MAGA's weighted war posts in
  both phases, so that tier's weighted cell is close to one account.
- **Thin and early.** Twenty days: 41 and 44 war posts for the two MAGA
  camps (28 and 53 account-days), 31 for the administration and 13 for
  Trump, with intervals to match. Each pull adds to the phase until it
  closes, so these cells will move.

### Trump's own feed did not measurably soften

The X series above samples @POTUS at 1,295 posts, but @POTUS is the
official presidential account and all 1,295 are retweets, 1,277 of them
of @WhiteHouse. Trump's Truth Social feed is his own voice: 6,019 posts
from Apr 4 to Nov 22, 3,716 of them with text (the rest, most of them
images or videos with no caption, leave the denominator). Since Nov 2
they are scored by Opus 5 with the X tiers' prompt and model
(`teacher-check --source trump --all`, then `--merge`): all 3,716 (the
one post whose first answer could not be read was resent on Nov 3; the
494 new ones with text went in on Nov 22). His war posts are the 381
that Opus's topic class puts on the Iran war. The phases are the X
phases; the sixth, like the X series, ends on Nov 21, so his 12 posts
of Nov 22 wait for the next pull.

| Phase | War posts | share of posts | all posts | war posts (n) |
|---|--:|--:|--:|--:|
| Apr 4 -- Apr 21 | +0.51 [+0.39, +0.62] | 33% | +0.173 | 90 |
| Apr 22 -- Jun 17 | +0.37 [+0.25, +0.49] | 12% | +0.070 | 88 |
| Jun 18 -- Aug 17 | +0.46 [+0.39, +0.54] | 11% | +0.075 | 101 |
| Aug 18 -- Sep 18 | +0.53 [+0.44, +0.63] | 11% | +0.074 | 57 |
| Sep 19 -- Nov 1 | +0.40 [+0.27, +0.51] | 4% | +0.025 | 32 |
| Nov 2 -- Nov 21 | +0.43 [-0.01, +0.73] | 3% | +0.031 | 13 |

(`python -m src.cli phases --source trump`, Nov 22; the feed now holds
the rest of Oct 31 and Nov 1, 96 more posts with text in the midterm
hold, none of them a war post. The other topic definitions were rerun
on Nov 25; the contrasts below between two later phases, against
September or from the talks to the collapse, are the Nov 3 run's.)
The intervals overlap in every phase under the Opus class, the strict
Haiku labels (which put all six between +0.38 and +0.58) and, by 0.001,
the keyword pattern. Under the keyword-or-Haiku filter they no longer
do: Aug 18 -- Sep 18 (+0.43 [+0.36, +0.49]) and the midterm hold (+0.25
[+0.13, +0.36]) are just apart (0.363 against 0.356), as three of the
posts added to the hold count as war posts to that filter and none does
to Opus. His war posts were mildest in the talks phase under the Opus
class (+0.37), and level with the standoff's 11 posts under the strict
labels (+0.382 and +0.386); under the keyword pattern and the
keyword-or-Haiku filter the midterm hold (+0.25) and the standoff (+0.22
on 19) are milder than the talks (+0.30). The change from April to the
talks, -0.135 [-0.29, +0.02] under the Opus class, is not significant
under any of the four (the two alternate Opus readings in *Robustness
checks* do find it), and the direct September-minus-April contrast is
+0.025 [-0.11, +0.17] (+0.07 under the strict labels). The midterm hold,
against April, is -0.11 [-0.29, +0.04] (-0.05 [-0.24, +0.12] under the
strict labels) and against September -0.13 [-0.29, +0.01]: no measurable
change, though a drop of up to about 0.3 can't be ruled out, and under
the keyword-or-Haiku filter the drop from September is significant
(-0.16 [-0.30, -0.04]; the point is -0.18 with those three posts in).
What changed is how much he talks about it: a third of his posts in
April, 11-12% from late April to Sep 18, 4% in the midterm hold (32 war
posts in 874) and 3% in the standoff (13 in 396), the lowest of the war.
Over all his posts, his stance moved -0.15 [-0.24, -0.08] from the
strike phase to the midterm hold, -0.13 [-0.20, -0.08] of it the smaller
war share, and -0.14 [-0.23, -0.03] to the standoff. The standoff's 13
war posts are too few to read a level from (-0.08 [-0.56, +0.22] from
April). The administration's accounts on X also talked about the war far
less after the strike phase, but not in step with him: in the talks
phase his war share fell by nearly two-thirds (33% to 12%) and theirs by
about a third (40% to 26%); in the midterm hold his fell to 4% while
theirs went from 8% to 9%, and in the standoff his went to 3% and theirs
to 10%.

**What the distilled model got wrong.** Until Nov 2 the feed was scored
by the DeBERTa model distilled from the Opus labels
(`score_opus_distilled`), checked against Opus on 400 random posts.
Against Opus on the whole feed to Oct 31 it agrees at 0.78 Pearson (0.74
on its 368 war posts; the Nov 3 run), and its war-post mean is about
right on average (0.02 below Opus), but not phase by phase: it reads the
collapse phase's war posts 0.08 [0.03, 0.14] too low (+0.38 against
+0.46), which turns the talks-to-collapse change from +0.09 [-0.05,
+0.22] under Opus into -0.05 [-0.16, +0.07]. Together with the 110 posts
to Oct 31 that the keyword-or-Haiku filter took in and Opus puts off the
Iran war (+0.05 on average, the Nov 3 run; 120 and +0.04 to Nov 22),
that made the collapse and the midterm hold look like his mildest phases
(+0.30 and +0.29 in the table published before Nov 2), where under Opus
they are +0.46 and +0.40.

### Per-account detail

![War-post stance by account and phase](docs/figures/account_war_phases_score_opus.png)

The heatmap is the war-post view by account: the mean Opus stance of
each account's war posts in each phase and over the whole war (the
point estimates `phases --by user` writes, computed by `visualize` on
Nov 22; the six-phase by-user CSV of Nov 25,
`phases_x_user_score_opus_opus.csv`, has the same cells), with posts
with no text left out and a cell left blank under 5 war posts. Accounts run from most pro-war to
most anti-war over the whole war (Feb 1 -- Nov 21); red is pro-war and
blue anti-war, the blog post's colours. Generated Nov 22 (`visualize`
writes it as `account_war_phases_score_opus.png`).

- No account other than @BarakRavid, who stays at zero (-0.00 to
  +0.03), changes side in any phase.
- The anti-war end barely moves: through Sep 18 @SenSanders,
  @mtgreenee, @RealCandaceO, @TuckerCarlson and @Pontifex stay between
  -0.69 and -0.93 in every phase they have, and in the midterm hold
  @SenSanders (-0.94 on 10 war posts), @mtgreenee (-0.76) and
  @TuckerCarlson (-0.73) stay there; @RealCandaceO has 1 war post in the
  midterm hold and @Pontifex none after the collapse. @RealAlexJones
  moves most (-0.44 in the talks, -0.58 in the collapse, -0.51 from
  Aug 18 to Sep 18, -0.55 in the midterm hold, -0.62 in the standoff)
  and is the least anti-war of the anti-war MAGA accounts in every
  phase. @TuckerCarlson posts rarely (311 posts with text, 63 about the
  war, since February) but is anti-war in every phase he has (-0.68 to
  -0.82).
- On the pro-war side the administration's accounts soften less than
  the keyword-or-Haiku filter showed: @POTUS goes from +0.55 in the
  strike phase to +0.49 and +0.42 in the talks and the collapse, then
  +0.76 on 5 war posts from Aug 18 to Sep 18 and +0.42 on 6 in the
  midterm hold; @PeteHegseth from +0.61 to between +0.51 and +0.55
  (+0.51 in the midterm hold); @StateDept holds at +0.43 to +0.48 through
  Sep 18 and is at +0.38 on 9 in the midterm hold; @WhiteHouse, which
  now has a cell in every phase, is at +0.52, +0.43 and +0.54 through
  the collapse, +0.48 on 8 war posts from Aug 18 to Sep 18 and +0.50 on
  10 in the midterm hold. @marklevinshow is at +0.55 from Aug 18 to
  Sep 18 (26 war posts) and +0.59 in the midterm hold (22), and
  @LauraLoomer at +0.61 (22) and +0.55 (13). @SecRubio, the mildest, is
  at +0.15 on 8 in the midterm hold; @VP has too few war posts after the
  collapse for a cell.
- Over all posts (not shown), @mtgreenee (-0.327) and @Pontifex (-0.275)
  are the most anti-war accounts, with @TuckerCarlson (-0.268) and
  @RealCandaceO (-0.235) next; on war posts @SenSanders leads.
- On the posts Haiku scored (those collected by Sep 18) @SenSanders
  lands at -0.204 under Opus against -0.392 under Haiku: much of his
  output is procedural (war powers votes, hearings) and Opus reads it as
  neutral where Haiku read it as opposition.
- In the standoff (Nov 2 -- Nov 21) nine accounts have a cell:
  @LauraLoomer +0.64 (15 war posts), @PeteHegseth +0.59 (7),
  @WhiteHouse +0.54 (8), @marklevinshow +0.45 (26, his mildest phase),
  @StateDept +0.36 (9), @BarakRavid +0.03 (20), @RealAlexJones -0.62
  (19), @TuckerCarlson -0.68 (6) and @mtgreenee -0.77 (15). None
  changes side; @POTUS (3), @SecRubio (2), @VP (2), @RealCandaceO (4) and
  @SenSanders (2) are under 5, and the three religious accounts have
  none.
- Blank cells are under 5 war posts: @Pontifex and @USCCB after the
  strike phase (6 and 2 war posts across the five later phases),
  @VaticanNews from the collapse on (6), @RealCandaceO and @VP from
  Aug 18 (4, 1 and 4; 4, 3 and 2), @TuckerCarlson from Aug 18 to Sep 18
  (4), @SecRubio from Aug 18 to Sep 18 (none) and in the standoff (2),
  and @POTUS and @SenSanders in the standoff (3 and 2). Since the archive fill
  every account has posts across every phase (see *Data collection*);
  how densely a cell is sampled still varies (the caveat under *Nine
  months*).

### Audience replies: ten Trump posts, April to November

Every direct reply to ten Trump Truth Social posts (108,409 replies, 95%
to 99.7% of each post's reply count; 108,404 once 5 collected twice are
dropped, and the 101,376 of those with text are used below) scored with
RoBERTa and the distilled stance model, plus 11,344 random draws
labelled for stance by Claude Opus 5 (see *Population-level stance*);
the 1,157 replies of the first Opus label set, on the eight posts from
April to September, also carry Opus stance categories. The two November
posts were picked by a rule fixed before any of their replies was
collected: the two most-replied Trump posts of Nov 2-21 that Opus's
topic class puts on the Iran war (`docs/decisions.md`, 2026-11-22).
`event-study` still prints the table below over every reply, textless
ones included, so its figures differ.

| Post | Date | Replies | RoBERTa mean | Critical | Supportive |
|---|---|--:|--:|--:|--:|
| "Power Plant Day" rant | Apr 5 | 22,109 | -0.255 | 57% | 25% |
| "Whole civilisation will die" | Apr 7 | 15,282 | -0.387 | 64% | 18% |
| Two-week ceasefire | Apr 7 | 15,978 | -0.328 | 61% | 20% |
| "Hold off on our planned Military attack" | May 18 | 8,420 | **-0.498** | **72%** | 11% |
| "The Deal with Iran is now complete" | Jun 14 | 11,979 | **+0.200** | 34% | **52%** |
| "These fools, who think I haven't been tough enough" | Jun 18 | 3,913 | -0.428 | 68% | 15% |
| "Striking Iranian Targets near Hormuz" | Sep 1 | 4,193 | -0.273 | 58% | 23% |
| "Change the name Hormuz Strait to TRUMP STRAIT" | Sep 2 | 10,432 | -0.057 | 40% | 32% |
| "Pete Hegseth should be praised, not Impeached" | Nov 9 | 4,421 | -0.387 | 64% | 17% |
| "We don't need a deal with Iran" | Nov 12 | 4,649 | -0.363 | 61% | 17% |

The stance categories below are Opus 5's (cat-v2, Nov 2, on the eight
posts from April to September; the November posts have none): each of the
1,157 first-labelled replies read with the post it answers and filed as
`pro_war_supportive`, `pro_war_critical` (wants more force),
`pro_trump_antiwar`, `antiwar_betrayal`, `antiwar_opposition` or
`neutral_other`, then weighted back to each post's replies like the
stance shares, on the 1,071 first random draws (`reply-label report
--job cat-v2`). They replace the Haiku categories published before Nov
2, from a separate bucket-balanced sample that Haiku read without the
parent post. Read with the post, far fewer replies are anti-war: 22.5%
in some form across the eight posts against Haiku's 41.5%, and
betrayal 2.6% [1.3%, 4.1%] against 12.6% [10.2%, 15.2%].

- **Restraint was punished harder than escalation.** The May 18 post
  announcing a called-off attack is the most negative post in the
  dataset by valence, and half its replies are `pro_war_critical`
  (50.2% [40.0%, 60.5%]): people angry that Trump did not strike. The
  ceasefire post draws the same share (51.1% [42.3%, 59.9%]); no other
  post is above 27%.
- **The deal was the only thing the audience liked in tone.** June 14
  is the sole net-positive post by valence. Opus files a third of its
  replies (33%) as `pro_war_supportive`, 21% as `pro_war_critical` and
  37% as `neutral_other`; only 9.6% [5.0%, 14.5%] oppose the war
  outright, and it files none as betrayal or `pro_trump_antiwar`. On
  the stance shares below the post still leans anti-war, because the
  stance prompt counts praise for a deal against the war (the praise
  rule, see *How the reply labels are made*).
- **Renewed strikes re-consolidated the base.** The September 1 strikes
  post has the highest `pro_war_supportive` share (55% [46%, 64%]) and a
  betrayal share of 2.4%, while its population-level RoBERTa mean
  (-0.27) is close to the April "Power Plant Day" post's (-0.26).
- **The within-MAGA "betrayal" voice is small.** Opus files at most 8%
  [3%, 14%] of any post's replies as betrayal ("Whole civilisation will
  die"), 2-4% on the April rant, the hold-off, the strikes and "These
  fools" posts, and none on the ceasefire, deal and TRUMP STRAIT posts.
  Haiku, without the post and weighted the same way, had put it at 7-18%
  on seven of the eight (TRUMP STRAIT 2%).
- **The two posts added in September sit mid-range.** "These fools"
  (Jun 18), aimed at critics who say he hasn't been tough enough on
  Iran, is the second most negative by valence (-0.428), with 32%
  `pro_war_supportive`, 26% `pro_war_critical` and 3% betrayal, and the
  largest share of replies with no text (12%). "TRUMP STRAIT" (Sep 2)
  is close to neutral in tone (-0.057); Opus files 44% of its replies as
  `pro_war_supportive`, 36% as `neutral_other` and 3% as
  `pro_trump_antiwar` (Haiku 13%).

**Population-level stance.** The distilled stance model (see
*Stance-model experiments* below) scored every reply at its 256-token
training length. It was trained on broadcaster posts and reads replies
poorly: against the 1,157 replies with text that Opus labelled first
(see *How the reply labels are made*, below) it agrees at 0.58 Pearson
with 15% opposite-sign labels, and calls 63% of them pro-war where Opus
calls 49%; on all 1,430 sampled replies Opus has labelled, the two
November posts' included, it agrees at 0.58 with 12% opposite-sign
labels (`docs/decisions.md`, 2026-11-22: no drift on the new posts). So
the corrected figures in the table below rest on 11,344 Opus-labelled random draws: the
1,344 first draws (50 per sentiment bucket per post, those with text,
kept fixed in `data/processed/reply_sample_draws.parquet`) and 10,000
fresh draws made the same way (1,000 per post, kept fixed in
`reply_sample_draws_fresh.parquet`; 8,000 drawn on Nov 2 for the eight
posts, 7,995 labelled that day and 5 already labelled, and 2,000 on
Nov 22 for the two November posts). They are weighted back to each post's count of replies with
text by sentiment bucket, and the labels' figure in each bucket is moved by the gap between a
census scorer's average over every reply in the bucket and over the
draws there, times a slope fitted to that post's draws (a GREG estimator:
the slopes are refitted in every bootstrap replicate, and the three
shares are fitted together so they sum to 1). `python -m src.cli
reply-population` does it and writes
`reply_population_score_ctx_crossfit_v2.csv` (the `greg_*` columns; 95%
intervals from resampling within buckets, with a finite-population
correction per bucket).

The slope has been fitted since Nov 25. Before that it was fixed at 1 (the
scorer's figure shifted by its weighted gap to Opus; `assisted_*`, still
in the CSV), which trusts the scorer too far where its pro, anti and
neutral bands fit the labels' badly. Its level on a post is often off, so
its anti-war cut can miss the labels' even on a post where it ranks the
replies well: on the ceasefire it calls 69% of them anti-war where the
labels say 22%. The interval came out wider than the labels alone give in
18 of the 40 cases (four figures on ten posts), all but one of them
shares and six of them anti-war shares (by 37% on the ceasefire). With
the fitted slope it is wider in one (the Hegseth post's pro-war share, by
0.17 points) and narrower than at slope 1 in all 40: on the ten posts
together by 7% on the mean, 10% on the pro-war and 16% on the anti-war
share. The largest moves are 0.9 points on a share and 0.007 on a mean,
none outside its slope-1 interval (`docs/decisions.md`, 2026-11-25).

Since Nov 23 the census is not the distilled model but the
parent-post reply scorer cross-fitted on the pooled v2 labels
(`score_ctx_crossfit`, see *Stance-model experiments*): each post's
replies are scored by a fit that never saw that post's labels, so its
errors on the draws are out of sample, as the correction needs. It
tracks the labels within a post better than the distilled model on eight
of the ten posts (worse on Power Plant Day), so, both measured at slope
1, the mean's interval and the pro-war share's are narrower on nine of
them (the pooled mean's by 23%), and the correction removes its per-post
level offsets, so the estimates are the same: no post's moved outside
its old interval, and none by more than 0.023 on the mean or 2.4 points
on a share (`docs/decisions.md`, 2026-11-23). The figures published
before Nov 23, on the distilled model's census at slope 1, are kept in
`reply_population_score_opus_distilled_v2.csv`. Both changes together
move no figure by more than 0.022 on the mean or 2.3 points on a share,
and one out of its interval of then: TRUMP STRAIT's mean, +0.126 against
+0.106 [+0.091, +0.123]. The *Model
stance* column is still the distilled model's own reading. The estimand
is the replies with text: the 7,028 replies with none (an image or GIF,
or one or two characters) are left out, not imputed.
`reply-population --first-draws --col score_opus_distilled` gives the
table published before Nov 2, on the first draws alone, in its
`assisted_*` columns; the fresh draws cut the
intervals about threefold (the eight posts' anti-war share: 28% [25%,
31%] on the first draws, 29% [28%, 30%] pooled; rerun on Nov 25 over all
ten posts, 26% [22%, 29%] on the 1,344 first draws against 27% [26%, 28%]
pooled). That comparison and the corrected v2b figures below (the
praise rule) were run on the distilled model's census with the slope-1
correction and stay there (`--col score_opus_distilled`): each compares
two draw or label sets on one census and one estimator. The paired
v2 - v2b differences below are the labels alone.

| Post | Replies | RoBERTa valence | Model stance | **Opus-corrected stance** | Anti-war | Pro-war |
|---|--:|--:|--:|--:|--:|--:|
| "Power Plant Day" rant | 22,109 | -0.255 | +0.036 | +0.06 [+0.04, +0.08] | 32% | 38% |
| "Whole civilisation will die" | 15,282 | -0.387 | -0.011 | -0.08 [-0.10, -0.06] | **45%** | 36% |
| Two-week ceasefire | 15,978 | -0.328 | +0.195 | +0.23 [+0.21, +0.25] | 22% | 58% |
| "Hold off on our planned Military attack" | 8,420 | **-0.498** | +0.237 | **+0.42** [+0.41, +0.43] | 12% | **68%** |
| "The Deal with Iran is now complete" | 11,979 | +0.200 | +0.222 | -0.09 [-0.11, -0.08] | **48%** | 26% |
| "These fools, who think I haven't been tough enough" | 3,913 | -0.428 | +0.079 | +0.15 [+0.14, +0.17] | 13% | 39% |
| "Striking Iranian Targets near Hormuz" | 4,193 | -0.273 | +0.322 | **+0.42** [+0.40, +0.44] | 20% | **68%** |
| "Change the name Hormuz Strait to TRUMP STRAIT" | 10,432 | -0.057 | +0.058 | +0.13 [+0.12, +0.14] | 14% | 49% |
| "Pete Hegseth should be praised, not Impeached" | 4,421 | -0.387 | +0.072 | +0.03 [+0.02, +0.04] | 9% | 29% |
| "We don't need a deal with Iran" | 4,649 | -0.363 | +0.024 | +0.03 [+0.03, +0.04] | 6% | 12% |
| All ten | 101,376 | | +0.109 | +0.10 [+0.09, +0.11] | 27% | 43% |

- **The audience leans pro-war overall, though not on every post.**
  Across all ten posts it is 43% [42%, 43%] pro-war to 27% [27%, 28%]
  anti (mean +0.10 [+0.09, +0.11]). The other 30% take no position on
  the war; the distilled model's own scores leave only 13% neutral and
  call 55% pro-war. Eight
  of the ten posts have more pro-war than anti-war replies. On the eight
  posts from April to September alone, the basis published on Nov 2 (on
  the distilled model's census, at slope 1), it was 45% [44%, 46%] to
  29% [28%, 30%] (mean +0.11 [+0.10, +0.12]): the two November posts pull the pooled
  shares toward neutral.
- **The November audiences mostly take no side on the war.** Opus finds
  no position on the war in 62% of the replies to "praised, not
  Impeached" and 82% of those to "We don't need a deal", against 12% to
  49% on the eight earlier posts. What they do take leans pro-war: 29%
  to 9% (mean +0.03 [+0.02, +0.04]) and 12% to 6% (+0.03 [+0.03,
  +0.04]). Both posts are mainly domestic politics with Iran in a line:
  the first attacks Rep. Thomas Massie for trying to impeach Hegseth,
  citing "TWO VICTORIES, Venezuela and Iran"; the second moves Vance off
  Iran to crime in Democrat-run states and closes "We don't need a deal
  with Iran". The rule that picked them reads the post's topic, not what
  its repliers argue about. In tone the replies are as negative as most
  (RoBERTa -0.39 and -0.36, more negative than five of the eight earlier
  posts, which run from +0.20 to -0.50): tone, not stance.
- **Stance and tone diverge most on May 18.** The angriest post by
  valence (-0.50) has one of the two most hawkish audiences: 68% pro-war
  to 12% anti, mean +0.42 [+0.41, +0.43], level on the mean with the
  September strikes post (+0.42 [+0.40, +0.44], 68% to 20%) and ahead of
  it on pro-war minus anti-war (57 points against 47). The base was
  furious *that Trump held off*.
- **The June deal post has more anti-war than pro-war replies, by the
  praise rule**: 48% to 26%, mean -0.09 [-0.11, -0.08]. Read against the
  post, cheering the deal counts as backing de-escalation. Without that
  rule (v2b: the same prompt without it, on the first draws, at slope 1)
  the same audience is 15% anti-war to 35% pro-war, mean +0.12 [+0.04, +0.21]; on
  the replies both label, the rule moves the post's mean by -0.161
  [-0.198, -0.125] and its anti-war share from 19% to 46%. Under the
  first labels, which never saw the post, the same audience came out 63%
  pro-war (see below).
- **"Civilisation will die" leans anti-war**: 45% [43%, 47%] anti to
  36% [34%, 38%] pro, mean -0.08 [-0.10, -0.06]. The NYT's "majority
  critical" reading of that post was about tone; on stance the anti-war
  share is not a majority (its interval stops at 47%).
- **Loyal repliers are more hawkish, except on the deal.** `reply-loyalty`
  gives the Opus stance of low-, medium- and high-loyalty repliers (tiers
  from each replier's bio and account age on Nov 1), design-weighted by
  bucket from the labels alone (no correction, unlike the table): +0.071,
  +0.117 and +0.198 across the ten posts, high minus low +0.128
  [+0.08, +0.17] (+0.118 [+0.06, +0.17] within posts; on the
  eight earlier posts +0.145 [+0.10, +0.20] and +0.125 [+0.07, +0.18]).
  On the two November posts it is small (+0.06 [+0.02, +0.10] and +0.03
  [-0.03, +0.07]). The gap
  is largest on the Power Plant Day and September strikes posts (+0.30
  [+0.16, +0.44] and +0.29 [+0.19, +0.38]) and reverses on the deal post
  (-0.14 [-0.25, -0.02]), where the praise rule counts replies that
  cheer the deal as anti-war; it also reverses on the ceasefire, within
  its interval (-0.11 [-0.26, +0.04]). The high tier holds 701 of the
  labelled draws (523 on the eight earlier posts). On the 88 among the
  eight posts' first draws alone the gap is +0.073 [-0.06, +0.22] (the
  Nov 3 run), not measurable; before Nov 2 the README, on
  unweighted first-draw means, called the gradient not established.
- **"These fools" depends on the rater.** Opus 5.5, run as a second
  rater on the 1,157 first-labelled replies (`reply-label report --job
  v2-rater`), reads the 126 on this post very differently from Opus 5:
  49% anti-war against 14%, mean -0.02 against +0.10 (sample figures).
  On the other seven posts the two agree within about 6 points on both
  shares. Neither model is the reference here: the post's 13% anti-war
  above is Opus 5's reading, and Opus 5.5 would put it far higher.

**Who came back in November.** About half the November replies came from
accounts seen before: 48.9% of the replies with text to the two November
posts are from accounts that had replied to one of the eight earlier
posts, much as on the September posts (51% and 41% of their replies came
from accounts seen on an earlier tracked post). Those 3,287 accounts are
44.2% of the November repliers; 5.5% of the earlier posts' repliers were
seen again in November. `reply-crowd` splits the change in the audience
between the eight earlier posts and the two November posts into a term
for the accounts seen in both periods and a turnover term (accounts that
did not reply to the two November posts, and accounts new to these ten
posts). The figures are Opus's labels on the random draws alone, in
points of replies, each with its 95% design interval and then its
account-cluster interval ("accounts"):

- **Nearly all of the change in the no-side share, and most of the
  change in the pro-war share, is in the term for accounts seen in both
  periods.** The share of replies
  that took no side on the war (the November posts were mostly about
  other things) rose from 25.7% to 72.1%, +46.4 points [+44.6, +48.2].
  The term for accounts seen in both periods is +45.1 [+41.0, +48.7]
  (accounts [+40.8, +49.4]); turnover is +1.3 [-2.0, +4.7] (accounts
  [-2.6, +4.9]). The pro-war share fell from 45.1% to 20.1%, -25.0
  points [-26.5, -23.3]: -22.2 [-26.0, -18.0] (accounts [-27.0, -17.8])
  for the accounts seen in both periods, -2.8 [-6.7, +0.5] (accounts
  [-6.6, +1.6]) for turnover. The split is not measurable on the mean.
- **Against what any two posts show.** Between two of the eight earlier
  posts, the no-side share of the replies from accounts that replied to
  both differs by 17 points from one post to the other (root mean square
  over the 28 pairs, corrected for sampling noise: [14, 19]), and the
  rest of each post's crowd (the composition term) by 7 [4, 10]; between
  an earlier post and a November one, by 43 [40, 47] and 5 [0, 9]. From
  the three April posts to the two September ones (no November post),
  the term for accounts seen in both periods is +14.7 points [+9.6,
  +19.7] on the no-side share and +1.7 [-3.7, +7.1] on the pro-war
  share; turnover is -8.2 [-12.5, -3.6] and +9.5 [+4.8, +14.4].
  Against nearer earlier periods the November turnover on the pro-war
  share is larger
  (-6.5 [-11.5, -1.7] against the two September posts alone), but under
  every earlier period and robustness variant the term for accounts seen
  in both periods is the larger.
- **On the same post, returners sit slightly lower on the mean than
  one-off repliers.** A returner replied to another of the ten tracked
  posts (39% to 63% of a post's replies). Within posts, returners minus
  one-off repliers is -0.031 [-0.054, -0.010] on the mean (accounts
  [-0.054, -0.008]) and -1.5 points [-3.4, +0.5] on the pro-war share
  (accounts [-3.3, +0.5]), not measurable; the gap shows in the anti-war
  share (+3.3 points [+1.5, +5.1], descriptive). The mean's gap is about
  the same within the earlier posts (-0.032 [-0.057, -0.009]) and within
  the November ones (-0.022 [-0.039, -0.005]).

Exploratory: an account's replies, each measured from its post's mean,
correlate at +0.22 [+0.11, +0.33] between an earlier post and a November
one (271 accounts), against +0.45 [+0.35, +0.54] between two earlier
posts (487 accounts), with account-cluster intervals. This cannot tell whether anyone changed
their mind: each reply is read against the post it answers.

**How the crowd split is made.** `reply-crowd` (free;
`docs/decisions.md`, 2026-11-23) groups accounts by where they replied,
from every collected reply (textless ones too) keyed on the account id,
never by a label or a score. A returner replied to at least one other of
the ten tracked posts, a one-off to none. For the split, the late period
is the posts of phase 6 and the earlier period every post before it; an
account seen in both periods replied in both. The estimates use the Opus
labels alone (Opus direct), post-stratified by group within each post's
sentiment buckets on the known reply counts, so they are not quite the
corrected figures (the two periods' no-side and pro-war shares come out
within half a point of them). Each period's posts weigh by their
size, and the change is exactly the term for accounts seen in both
periods (the change in their replies' shares) plus turnover (the
one-period groups' gaps to the accounts seen in both on the same posts,
weighted by their shares). The
95% intervals come from 1,000 bootstrap replicates of the draws within
buckets, shared by every term; the account-cluster intervals resample
accounts across all posts at once. The reference is the same split over
every pair of posts, the benchmark the split from phase 1's three posts
to phase 4's two. A model-assisted version on the cross-fit scorer
agrees (no-side term +45.6 against +45.1 points). The headline rows were
fixed in `docs/decisions.md` before the 1,000-replicate run but after
previews had been seen; which leads, the split, was the owner's call
after it.

**How the reply labels are made.** Opus 5 reads each sampled reply in
full together with the Trump post it answers, and is asked for the reply
author's position on the war (U.S. military action against Iran), not
the tone. A reply that only agrees with or praises the post takes the
post's position in context: praise for a ceasefire, a deal or holding
off leans against the war, praise for a strike leans for it (the praise
rule). The author's handle is left out. These labels (v2, Oct 5,
`reply-teacher-check --v2`; the fresh draws got the same prompt and
model on Nov 2 and Nov 22, as did the November posts' first draws)
replaced a first set (v1, kept as history)
made with the broadcaster prompt, which asks for sentiment, names the
author, never showed the parent post, and saw 423 of the replies cut to
100 characters. On the same 1,157 replies the two sets agree at only
0.55 Pearson, with 17% opposite-sign pairs, and about as poorly where v1
saw the whole reply (0.56) as where it saw the cut text (0.54): the
prompt, not the cut, made the difference. A rough keyword check shows
what changed. Of the 87 replies under the ceasefire, hold-off and deal
posts that only express agreement (an assent word such as "thank",
"amen" or "great" and no word about war, peace, a deal or a strike), v1
labelled 74% pro-war and v2 9%, with 59% anti-war. Under the September
strikes post the 28 such replies stay pro-war (86% under v1, 93% under
v2). That is what moved the deal post from pro-war to anti-war. Under
the hold-off post the change runs the other way: angry replies, which v1
often scored anti-war, now read against the post as wanting the strike
(of the 19 sampled replies Haiku files as `pro_war_critical`, v1 called
26% anti-war, v2 5%), and the post's estimate went from +0.07 to +0.37
on the first draws (+0.41 with the fresh ones, on the same distilled
census at slope 1; +0.42 in the table above).

**The praise rule, measured.** v2b (Nov 2, `reply-label report --job
v2b`) is the v2 prompt without the praise rule, on the same 1,157
replies of the eight posts from April to September. The two agree at 0.95 Pearson with 1.7% opposite-sign pairs,
and the rule matters on two posts. On the deal post it moves the
anti-war share from 19% to 46% (above). On TRUMP STRAIT it works the
other way, praise for the post taking its hawkish position: without the
rule the corrected pro-war share on the first draws (at slope 1) falls
from 49% to 31%, and the mean moves -0.070 [-0.089, -0.051] on the paired
draws. Across all eight posts the rule moves the mean by only -0.012
[-0.022, -0.003] and the anti-war share from 21% to 27% (the labels
alone, paired; the Nov 3 run; the Nov 25 rerun gives the same per-post
figures and no pooled one, as the two November posts have no v2b label).
Without the rule all eight posts lean pro-war on the corrected shares
(first draws, at slope 1). The rule stays in the labels of record
(`docs/decisions.md`, 2026-11-02): a reply that cheers a deal does
oppose escalation.

The category shares in the first set of bullets are population figures,
weighted like the stance shares, but on the 1,071 first draws only, so
their intervals are wide. In the population table every column is a
population figure: RoBERTa valence, model stance, and the Opus-corrected
stance with its anti-war and pro-war shares. RoBERTa's blind spots are
the same as on the broadcaster data: on Haiku's categories,
`pro_war_critical` replies read as negative (-0.55) and
`pro_trump_antiwar` replies read as positive (+0.13).

## Methodology

### Data collection

- X/Twitter: v2 API, per-account JSONL caching, incremental refresh
  (each run appends only tweets newer than the latest cached one),
  capped at 500 tweets per account per run to control cost
  ($0.005/read). Through Sep 18, long gaps were walked in two-week
  slices with the cap shared evenly across slices, so a cap hit costs
  part of a fortnight rather than whole months. But a capped slice keeps
  only its newest posts: for the heaviest accounts that is the last day
  or two of each fortnight (a median of 0.7 days for @RealAlexJones, 1.6
  for @marklevinshow), and as the slices ended on the same weekday and
  hour, those blocks were 72-78% Saturday and Sunday posts. The five
  most prolific accounts were sampled at 450 for the May-September
  refresh, and eight others hit the cap in some slices too. The Nov 1
  pull (Sep 18 to Nov 1) and the Nov 22 pull (Nov 1 to Nov 22: 875
  posts in 245 windows) walked each gap in 35-hour windows instead,
  whose ends move 11 hours round the clock each time (every 24 windows,
  exactly 5 weeks, end once at every clock hour and 3 or 4 times on
  every weekday). 11 accounts keep
  the newest 5 posts of every window (about 48 per 14 days, the
  May-September density, spread over every hour and weekday) and the
  other 6 are read whole (`docs/decisions.md`, 2026-10-31). The archive
  fill below put every hole on the same grid, but the stretches read
  earlier keep the density they were read at, so changes between phases
  for the sampled accounts, and for the tiers that hold them, mix shifts
  in density with real change.
- On Nov 3 the holes the timeline had left were filled from X's
  full-archive search (`x-archive fill`, `search/all`), which reaches an
  account's whole history, where the timeline stops at its latest ~3,200
  posts, and returns retweets. The fill used collect's own windows and
  rule, so the filled stretches follow the 35-hour design: each
  account's collect windows as they are, stepped back to Feb 1 in
  35-hour steps, with the newest 5 posts of each window for the 11
  sampled accounts and every post X counts for the 6 read whole. Each
  request was bounded by the ids of the posts already held, so none was
  bought twice (`docs/decisions.md`, 2026-11-02). It filled the late
  starts (nine accounts had started between Feb 21 and Apr 9; every
  account now starts on Feb 1-4), the timeline-horizon holes of May to
  July, @WhiteHouse, of which the cache had held 8% of X's Feb-Oct count
  (nothing before Apr 9, and posts in only 5 of the Nov 1 pull's 31
  windows; it now holds 10-44% of X's count every month, at 5 posts a
  window), and the collect windows that came back short or empty, among them all
  57 where X's own counts showed a failed fetch. Its 1,162 windows added
  4,744 posts (4,575 with text, 970 of them war posts), scored by VADER,
  RoBERTa and Opus 5 and given an Opus topic class like the rest (but
  no Haiku stance). X bills search/all $0.005 a post returned and
  nothing a request: 5,328 posts for $26.64, the rest of each page
  (search/all returns at least 10) kept aside, outside the analysis. The
  6 accounts read whole now hold at least 97% of X's count in every
  month. After the Nov 22 pull the same fill topped up the 38 windows it
  left empty or short (72 posts stored, $0.47), so phase 6 is read at
  the 35-hour design throughout.
- Retweets count as the account's own messaging (so do Trump's
  ReTruths, and his quote posts with no words of their own, which carry
  the quoted text as a ReTruth does). They are 33% of the X account
  posts (8,320 of 25,477) and 67% of the administration's; @POTUS, the
  official presidential account, posted nothing but retweets (1,295,
  1,277 of them of @WhiteHouse). The timeline returns a retweet's text
  cut to about 140 characters, and the collector does not fetch the
  original, so
  retweets are scored on that prefix (the Oct 4 re-read below left
  them as they are).
- Until Oct 4 the collector did not request X's `note_tweet` field, so
  posts over 280 characters were stored cut at 280. On Oct 4 the 2,981
  cached original posts that could have been cut were re-read by id
  (`x-backfill-text`): 2,571 were longer and now hold their full text,
  and their VADER, RoBERTa, Haiku, topic and Opus scores were redone
  from it (the old ones are archived in `*_superseded.parquet`). They
  were 22% of the war posts through Sep 18, 41% of the religious tier's
  and 35% of pro-war MAGA's (by the keyword-or-Haiku flag then in use).
  The re-read moved tier-phase war-post means by at most
  0.05 and raised war shares by up to about 2 points, as the full text
  shows more war content. New collections get the full text.
- Posts and replies with no text (fewer than 3 characters once links
  and a leading "RT @x: " or "RT: " are removed, `src/text_rules.py`)
  are not scored and leave every share and mean: 724 X posts (nearly
  all bare links), 2,303 of Trump's 6,019 Truth Social posts and 7,028
  replies.
- On Oct 6 every one of Trump's posts with no words of its own was
  re-read by id (`ts-fill-text`, free): 1,589 are images or videos with
  no caption and 231 quote one of his own earlier posts. None is a
  ReTruth whose text was dropped; the cache's 185 ReTruths have their
  text. Until then the collector ignored quotes, storing them empty or as
  Truth Social's bare "RT: <link>" fallback, and the 198 fallbacks had
  been scored on the link. A quote with no words of its own now carries
  the quoted text, as a ReTruth does, but only 10 of the 231 quoted posts
  have text: those 10 gained it and the other 221 have none. That took
  188 posts out of the denominators (2,738 with text before, 2,550 after),
  raising Trump's war shares by about 1 to 2 points; his war posts and
  their means did not change.
- Keyword searches use `/search/recent`, which only reaches back 7
  days. Searches were refreshed on Apr 16 and May 12 and not since, so
  the search tier covers Feb 1 to May 12 with a gap from roughly Apr 20
  to May 5, and is excluded from the phase comparisons above.
- Truth Social: `curl_cffi` (Cloudflare bypass). Account feeds via the
  public API with an incremental, resume-safe refresh (Trump's feed was
  last refreshed to Nov 22, anonymously); replies via the
  authenticated v2 descendants endpoint after a one-time `ts-login`
  (Truth Social's new-device security-code check).
- Window: Feb 1 -- Nov 21, 2026 for accounts (every account from Feb 1-4
  since the archive fill), to the last whole UTC day of the Nov 22 pull,
  with pre-war context events back to Jun 2025. The sixth phase, from
  Nov 2, ends at `ANALYSIS_END`, which rolls to each pull's last whole
  day until the phase closes (`docs/decisions.md`, 2026-11-22). What is
  still the Nov 3 run over Feb 1 -- Nov 1 is marked where it stands.

### Sentiment scoring

Four scorers, in order of cost:

1. VADER -- rule-based lexicon baseline. Can't distinguish "we
   destroyed their nuclear facility" (triumphant) from "destroyed"
   (negative lexical). Included to show why lexicon-based sentiment
   fails on war rhetoric.
2. RoBERTa -- `cardiffnlp/twitter-roberta-base-sentiment-latest`,
   fine-tuned on Twitter text. A valence signal, not a stance signal:
   it has a systematic positive bias on institutional language and
   sign-flips the religious tier. Batched CPU inference with memory
   checkpointing (the pipeline runs on a fanless mini PC).
3. Claude Haiku stance -- JSON-scored stance from -1.0 (anti-war) to
   +1.0 (pro-war), with an `off_topic` pre-filter. Run over every post
   collected by Sep 18; the 1,903 posts with text from the Nov 1 pull,
   the 4,575 from the Nov 3 archive fill and the 928 from the Nov 22
   pull and its fill have no Haiku score (7,406 of the 24,753 account
   posts with text). Good on most tiers but reads
   angry hawkish posts as anti-war (see *Stance-model experiments*).
4. Claude Opus 5 stance -- the same prompt, verbatim, at low effort,
   over every labelled post through the Message Batches API (half
   price), and since Nov 2 over Trump's whole feed. The stance of
   record for every number in this README.

The shared prompt (`llm_prompt` in `src/analysis/sentiment.py`, also
used for Trump's feed, the Opus 5.5 second rater, the local models and
the first, v1 Opus reply labels; the current reply labels have their
own prompt, see
*Audience replies*) asks for the
*sentiment* of a post about the Iran war, names its author, and sets
the scale from "very negative/anti-war" to "very positive/pro-war". It
ties negative to anti-war in its own words, which leaves room for the
tone reading that trips Haiku on the pro-war tier.

Which posts are about the war is a separate Opus 5 call, the
stance-topic prompt (`post-label --job stance-topic` on the posts the
keyword pattern or Haiku flagged and on 1,500 random others, then
`--job stance-topic-census` on every remaining post with text, Nov 2;
the archive fill's posts went through the same two jobs on Nov 3, and
the Nov 22 pull's on Nov 22).
It classes each post as about the Iran war, about war or peace in
general, about another conflict, or not about war, and gives a stance
of its own, used only as a check (*Robustness checks*). A post is a war
post when its class is the Iran war.

### Robustness checks

All free to rerun from the cached data and labels
(`src/analysis/inference.py`, `src/analysis/post_labels.py`); the label
jobs some of them rest on are in *Cost*. The alternate topic definitions
and scorers were rerun on six phases (Feb 1 -- Nov 21) on Nov 25, and the
census counts are the Nov 22 label report's. The checks whose labels stop
before November (the second rater, the hidden handle, v2b, the reply
categories) cannot cover the sixth phase, and figures marked Nov 3 are
over Feb 1 -- Nov 1 and in no rerun file:

- **What counts as a war post.** The stance prompt makes Opus score
  every post, and it gives off-topic posts a stance from the author
  (Hegseth's "It's time." +0.40, Levin's "Amen" +0.60). Four
  definitions of "about the war": Opus 5's topic class on every post
  (the stance-topic prompt, see *Sentiment scoring*; the default since
  Nov 2, 23.0% of X posts with text); a keyword pattern
  (`WAR_TOPIC_PATTERN`, loose: misses unnamed strikes, catches "culture
  war"; 20.8%); a Haiku 4.5 yes/no label on every post (`topic-label`,
  Batch API, $3.70 for 22,197 posts in September, $0.62 for 2,890 on
  Oct 4, mostly the posts re-read in full, $0.49 for 2,666 on Nov 2
  (the Nov 1 pull, Trump's 672 new posts and the 91 link shares
  resubmitted on every run), and $0.78 for 4,671 on Nov 3 (the archive
  fill's 4,575 posts with text and the 96 link shares still without a
  label); strict: drops the Pope's war appeals
  that never name Iran; posts with text it has no label for, 31 on X
  and 36 in Trump's feed, fall back to the keyword; 13.6%); and either
  of the last two (the default until Nov 2; 22.9%).
- **How far off the old default was.** The census settles it. Of the
  24,753 X posts with text to Nov 22, Opus puts 5,691 on the Iran war:
  1,625 of them (29%) were flagged by neither the keyword nor Haiku, and
  1,595 of the 5,661 the old default took (28%) are, to Opus, off the
  Iran war. On X and in Trump's feed together, posts only the keyword
  caught are a third Iran-war (31.1% of 2,434); posts Haiku flagged
  nearly all are (97.5% of the 514 only Haiku flagged, 99.2% of the 3,181
  both flagged). The 1,500 random unflagged posts, drawn and labelled
  before the census and the archive fill, put the missed posts at 8.9%
  [7.6%, 10.5%] of the unflagged ones, about 1,706 [1,450, 2,002] of the
  19,092 unflagged now; the census count falls inside, and so does every
  tier's. Missed posts are 40% of pro-war MAGA's war posts (528 of them
  @marklevinshow's on Nov 3), 31% of the administration's, 20% of
  anti-war MAGA's, 17% of media's, 10% of the religious tier's and 2% of
  the opposition's; off-topic posts were 75% of what the old default
  called the religious tier's war posts (227 of 303) and 43% of the
  opposition's. Both errors were larger late in the war, up to the
  midterm hold: on X the off-topic share of the old default's war posts
  rose from 19% in the strike phase to 54% in the hold, and the missed
  share of Opus's war posts from 28% to 41% (Nov 3). In the standoff both
  ease: with Trump's feed, which the six-phase counts include, the
  off-topic share goes 19%, 52% and 41% (strike phase, hold, standoff)
  and the missed share 27%, 37% and 32%. Missed posts lean the way their
  tier's flagged ones do (admin +0.44 against +0.51, pro-war MAGA +0.50
  against +0.62, anti-war MAGA -0.62 against -0.58); the off-topic ones
  the old default took are milder (admin +0.17, pro-war MAGA +0.32),
  which pulled its late-phase cells toward zero. In Trump's feed Opus
  puts 381 of the 3,716 posts with text on the Iran war; 33 were flagged
  by neither filter and 120 of the 468 the old default took are off it
  (18.8% of the 133 only the keyword caught were on it, Nov 3).
- **The headline gaps hold under all four definitions over the whole
  war.** Through Nov 21 each keeps its sign and order: the MAGA war-post
  gap (1.08 to 1.21 over the whole war, 0.90 to 1.29 in any phase),
  pro-war MAGA above the administration (+0.08 to +0.11 over the whole
  war; the whole-war intervals were apart under all four in the Nov 3 run
  and have not been recomputed), the administration's softening into the
  collapse (significant under all four, only just under the Opus class)
  and its shrinking war share (40% in the strike phase to 10% in the
  standoff under the Opus class, 33% to 11%, 28% to 11% and 25% to 3%
  under the keyword-or-Haiku filter, the keyword pattern and the strict
  labels; it is well below the strike phase from the collapse on under
  all four, while in the talks the keyword pattern's fall, 28% [25%, 31%]
  to 24% [20%, 29%], is not significant: share effect -0.01 [-0.03,
  +0.01]). Anti-war MAGA is hardest in the standoff under all four by
  point estimate only: by 0.01 over the collapse under the
  keyword-or-Haiku filter and the keyword pattern (-0.614 against -0.603
  and -0.600), by 0.03 under the Opus class and by 0.04 over the midterm
  hold under the strict labels, with the intervals overlapping under all
  four. In the five closed phases it is hardest in the collapse under
  three and in the midterm hold under the strict labels.
- **Four claims that held to Nov 1 do not all hold through Nov 21.**
  Pro-war MAGA above the administration is not established for the
  standoff on its own: +0.28, measurable, under the keyword-or-Haiku
  filter and the keyword pattern, +0.04 [-0.10, +0.21] under the Opus
  class and -0.015 [-0.22, +0.18], on 20 and 10 posts, under the
  strict labels: not measurable under either of these two. Before the
  standoff it is positive in every phase under all four, though not
  significant in every one. The administration's midterm-hold low is
  the lowest point estimate of the war under the Opus class alone (by
  0.02); under the keyword pattern and the keyword-or-Haiku filter the
  standoff is lower (+0.19 against +0.26 and +0.29, and -0.31 from the
  strike phase, significant), and under the strict labels the collapse
  is, as before. Trump's phase intervals all overlap under three
  definitions, not four: under the keyword-or-Haiku filter Aug 18 --
  Sep 18 and the midterm hold are just apart, and under the keyword
  pattern they overlap by 0.001 (*Trump's own feed*). And against the
  strict labels one cell now moves by more than 0.1, below.
- **Several results depended on the definition before the standoff too**
  (*Nine months*). The main ones: the administration's September
  rebound, which the Opus class and the strict labels show and the
  keyword pattern and the keyword-or-Haiku filter do not; its change
  from the strike phase to the midterm hold, significant under those two
  alone (-0.23 and -0.22, against -0.08 and -0.10); how much of its
  all-post fall to the hold is volume (78%, 63%, 47% and 34% under the
  Opus class, the strict labels, the keyword-or-Haiku filter and the
  keyword pattern); pro-war MAGA's level after the talks, no measurable
  change from the strike phase under the Opus class and the strict
  labels and -0.11 to -0.13, measurable, in each phase from the collapse
  to the hold under the other two (in the standoff it is not significant
  under any of the four, -0.07 to -0.12); and anti-war MAGA's September
  easing from the collapse (+0.15, significant under the same two only;
  the Nov 3 run). The pattern and the filter are close to one test: the
  filter contains the pattern, and from Nov 2 they pick nearly the same
  posts (35 and 34 of the administration's). The off-topic posts they
  take in, milder as above, pull their later cells toward zero.
- **Levels hold less well.** Against the old default 13 of the 35 X
  tier-phase cells move by more than 0.1 to the Opus class, up to 0.31
  (the religious tier in the collapse, 44 old-default war posts against
  8); in the standoff the administration's moves by 0.29 (+0.19 to
  +0.48) and the opposition's by 0.21 (3 posts against 2). Trump's
  phases move by up to 0.21 (the standoff, 19 posts against 13; 0.15 in
  the midterm hold) and single accounts' whole-war means by up to 0.14
  (@TuckerCarlson). Against the strict Haiku labels the Opus class moves
  1 of 33 cells by more than 0.1 (the administration in the standoff,
  +0.48 on 31 posts against +0.595 on 10: 0.113; at most 0.097 in the
  first five phases, pro-war MAGA in the strike phase), Trump's phases by
  up to 0.06 and single accounts by up to 0.09 (@LauraLoomer): on levels
  it sits close to the strict labels, with 69% more war posts. Some cells
  are too sparse to read under any definition: the religious tier has 11,
  8, 2, 1 and 0 Opus war posts in the last five phases (7, 2, 0, 0 and 0
  strict), @Pontifex 16 in all (4 strict), and the strict labels leave
  the administration 10 in the standoff.
- **Uncertainty.** 95% intervals resample account-days within each
  account (1,000 replicates), so same-day posts move together. Each
  account keeps its total number of days, but they are drawn from its
  whole series, so its days in any one phase, and its weight within a
  tier, vary between replicates. They are sampling noise for these 17
  accounts, not a claim about accounts we did not track. Overlapping
  intervals are not a test of no change: the phase-to-phase changes
  quoted above are direct contrasts on the same replicates.
- **Shift-share decomposition.** A tier's all-post change between two
  phases splits exactly into (change in war share) x (war-post mean minus
  other-post mean), (average war share) x (change in war-post stance),
  and the same for other posts, each with its own interval.
- **Opus test-retest.** 497 posts were labelled twice by Opus 5, once
  through the direct API (the teacher check) and once in the batch
  relabel: 82% identical scores, 95% within 0.1, Pearson 0.991, no
  opposite-sign pairs (`teacher-retest`). The 82% is flattered by the
  270 pairs where both labels are exactly 0; among the rest, 61% are
  identical. Label noise is small next to every effect reported.
- **A second rater, Opus 5.5.** Claude Opus 5.5 relabelled with
  score_opus's prompt the 4,925 X and Trump posts the old default called
  war posts before the archive fill (`post-label --job rater`, column
  `score_opus55`). The fill's 1,024 new candidates and the Nov 22 pull's
  180 have no Opus 5.5 label: it covers 3,269 of the 5,690 X war posts
  and 336 of Trump's 381, and none in the standoff, so this check says
  nothing about the sixth phase (its rows there are missing from the
  CSVs) and rests on the posts collected before the fill. Those are only
  posts the old default flagged, not a random set (none of the 1,625 it
  missed), and they thin out late: 87 of the administration's 232 war
  posts in the collapse, 24 of 69 in September and 22 of 68 in the
  midterm hold; 50 of 136, 14 of 48 and 14 of 35 of pro-war MAGA's; 50
  of 131, 39 of 65 and 35 of 54 of anti-war MAGA's. It agrees with Opus
  5 at 0.97 Pearson. It reads the anti-war-leaning tiers milder
  (anti-war MAGA +0.12, opposition +0.12, religious +0.17 on average)
  and the rest about the same (admin -0.03, pro-war MAGA -0.01, media
  -0.00, Trump -0.02). On the same 3,269 Opus-class X war posts the MAGA
  gap is 1.11 [1.07, 1.16] under Opus 5.5 against 1.22 [1.17, 1.26]
  under Opus 5, pro-war MAGA stays above the administration (+0.13
  against +0.11), @Pontifex stays apart from @SenSanders (+0.06 under
  both, the Opus 5.5 interval touching zero), and every change from the
  strike phase that is significant under one rater has the same sign
  under the other, through the midterm hold (where pro-war MAGA's lead
  over the administration is +0.17 [-0.00, +0.37] under Opus 5.5, on 14
  and 22 posts). Its weekly MAGA gap runs from 0.92 to 1.39 on the weeks
  it covers. On Trump's flagged war posts it puts the talks phase
  measurably below April, -0.184 [-0.32, -0.03], where Opus 5 does not;
  the later phases, through the midterm hold, are not measurably below
  April under either.
- **The stance-topic prompt's own score.** The prompt that gives the
  topic class also gives a stance (`score_opus_stance`), on every post
  it puts on the Iran war, the standoff's included. On the 4,414
  flagged posts it puts there it agrees with score_opus at 0.97
  Pearson and runs 0.046 more pro-war on average (0.09 on pro-war
  MAGA). On all 5,690 X war posts it widens the MAGA gap in every
  phase (1.27, 1.11, 1.28, 1.24, 1.31 and 1.39, against 1.17, 1.02,
  1.21, 1.15, 1.23 and 1.21 on score_opus) and keeps pro-war MAGA
  above the administration in the midterm hold (+0.177 [+0.08, +0.28])
  and in the standoff (+0.166 [+0.05, +0.31]), where score_opus finds
  no measurable lead. On it the administration's dip in the talks is
  measurable (-0.07 [-0.13, -0.02] from the strike phase) and the
  collapse's is not (-0.06 [-0.12, +0.01]). Like Opus 5.5, it puts
  Trump's talks phase measurably below April (-0.185 [-0.32, -0.04])
  and none of his later phases.
- **Hiding the author's handle.** Both stance prompts name the post's
  author. The stance-topic prompt was rerun without the handle on a
  paired subsample of 1,957 posts drawn before the archive fill, so
  without the sixth phase (`post-label --job stance-topic-nohandle`). On
  the 1,335 pairs both runs put on the Iran war, hiding the handle moves pro-war MAGA -0.107
  [-0.129, -0.085] and
  the administration -0.063 [-0.078, -0.048], anti-war MAGA +0.070
  [+0.052, +0.088], the religious tier +0.044 [+0.024, +0.063] and the
  opposition +0.028 [+0.008, +0.049], all toward zero, and media +0.044
  [+0.021, +0.066], away from it. The MAGA gap shrinks from 1.299
  [1.245, 1.349] to 1.122 [1.058, 1.182], a change of -0.177 [-0.207,
  -0.150] (14%); against score_opus on the same posts (1.234) the drop
  is -0.113 [-0.144, -0.085] (9%). Some of the camps' distance is the
  reader knowing who wrote the post; most of it survives without the
  name.
- **Reply population shares** are corrected against Opus labels (made
  from the full reply and the post it answers) on a random,
  bucket-stratified sample of 11,344 replies with text, with v2b (no
  praise rule; the eight posts from April to September only) beside
  them, Opus 5.5 as a second rater on 1,157 of them
  and Opus categories read with the post (see *Audience replies*). Opus
  5.5 agrees with the v2 labels at 0.94 Pearson (mean absolute
  difference 0.11, 43 opposite-sign pairs on 1,157 replies) and reads
  30% of them anti-war against 24%, with by far the largest difference
  on "These fools".

### Event overlay

171 events are catalogued in `config/timeline.py` (military strikes,
diplomatic moments, polling, media events) and overlaid on time-series
plots. The first 36 cover the pre-war build-up through Apr 15; 48 more,
added Sep 2026 from a web-research pass with independent fact-checking,
cover May 12 -- Sep 15 (the Islamabad MOU of Jun 17, its collapse Jul 8,
expiry Aug 17, and the renewed strikes of September); 54 more, added
Nov 2026 the same way, cover Sep 17 -- Oct 31 (the midterm hold,
including Trump's Oct 8 pledge of no attack before the midterms); 33
more, added Nov 22 the same way (from 80 candidates), cover Nov 1 --
Nov 21 (the midterms and the standoff after them). Each
event carries an importance score; `EVENT_LABEL_MIN_IMPORTANCE` in
settings controls which get labelled on plots. Source URLs for the new
events are in `docs/timeline_candidates_2026-05-12_to_2026-09-15.json`,
`docs/timeline_candidates_2026-09-16_to_2026-10-31.json` and
`docs/timeline_candidates_2026-11-01_to_2026-11-22.json`. Both data
layers run to Nov 21 or later, so every event is plotted.

## Stance-model experiments (GPU, Sep 2026)

Can the per-post Haiku call be replaced by something that runs free on
the homelab's RTX 3080? Three one-shot Kubernetes Jobs (`k8s/README.md`),
all evaluated on the same per-tier held-out split against the Haiku
labels the dataset carries:

| Candidate | Pearson | MAE | Sign agreement | Sign flips |
|---|--:|--:|--:|--:|
| RoBERTa valence (`score_transformer`, the current quick-look scorer) | 0.28 | 0.45 | 38% | 14.9% |
| Qwen2.5-7B-Instruct, 4-bit, same prompt as Haiku (920 posts) | 0.47 | 0.38 | 49% | 9.7% |
| Qwen3-8B, 4-bit, thinking off, same prompt (920 posts) | 0.48 | 0.38 | 63% | 8.8% |
| Qwen3-8B, 4-bit, thinking on, 1,024-token budget (363 of 399 posts parsed) | 0.59 | 0.32 | 68% | 5.2% |
| RoBERTa-large fine-tuned on the Haiku labels (3,893 posts) | 0.75 | 0.15 | 78% | 4.9% |
| DeBERTa-v3-large fine-tuned on the Haiku labels (3,893 posts) | 0.79 | 0.14 | 78% | 4.1% |
| **DeBERTa-v3-large fine-tuned on the Opus labels** (3,881 posts, vs Opus) | **0.88** | **0.11** | 78% | **2.1%** |
| Full recipe sweep on the Opus labels: six RoBERTa variants 0.81 to 0.87, DeBERTa at 256 tokens **0.869** (SD 0.011 over 5 folds) | | | | |

The distilled encoder is the clear winner: 7.5 minutes of training, then
all 98,668 replies in about 20 minutes. A recipe sweep put six RoBERTa variants between 0.71 and 0.75
Pearson, and DeBERTa-v3-large (fit with 8-bit AdamW and gradient
checkpointing to fit the 10 GB card) at 0.79. The winner cross-validates
at **0.79 Pearson (SD 0.003 over 5 folds)** with 78% sign agreement and
4.5% flips. Architecture bought four points; the rest of the gap to a
perfect reproduction is the labels' own noise (Haiku agrees with Opus 5 at
only 0.64), which is what the Opus relabel below addresses. It is strongest exactly where the valence
model failed, 0.90 Pearson and 0.4% flips on the religious tier. The
open 7B/8B models with the Claude prompt are only modestly better than
valence and not a Haiku substitute; the 2025 generation (Qwen3) fixes
many sign errors (63% agreement vs 49%) but its correlation with the
teacher is unchanged, and it is weakest on the admin tier (0.18).
Letting it reason first lifts it to 0.59 with 5% flips, at a price:
9% of answers never reached JSON inside the token budget and 399 posts
took 2.6 hours, so it is neither accurate enough to replace the
distilled model nor fast enough to score 83,000 replies.

**The relabel.** Every labelled post was re-scored by Claude Opus 5
through the Batch API (19,452 of 19,457 parsed after one resubmit, about $31). Retrained on
those labels, the same DeBERTa recipe reproduces its teacher at 0.88
Pearson with 2.1% flips, against 0.79 and 4.1% on Haiku's: the Opus
labels are simply more self-consistent, so the "ceiling is the labels"
diagnosis was right. Per tier the Opus-taught model reaches 0.90 on
admin, 0.91 on religious and 0.82 on the pro-war tier where the
Haiku-taught one had its second-weakest result. On the same held-out
rows, RoBERTa valence agrees with Opus stance at 0.06 Pearson, which is
to say not at all. Rerunning the whole recipe sweep on the Opus labels moved every recipe
up by about a tenth and kept DeBERTa-v3-large on top, though not the
order within it or among the RoBERTa variants. The 256-token recipe
scored 0.8757 against 0.8712 at 128 tokens, a margin of 0.0045, smaller
than the 0.0051 between two runs of the identical 128-token recipe
(0.8712 and 0.8763), so the two are a tie; the 256-token fit cross-validates at
0.869 (SD 0.011 over 5 folds) with 2.4% flips. Its full-label fit is
`data/models/stance_distilled_final_score_opus/`, the reply scorer of
record (`score_opus_distilled`), run at its 256-token training length.
In October the posts re-read in full (see *Data collection*) were
relabelled by Opus from their full text; the distilled model was not
retrained, so it learned those posts from their cut text.

**Mixing replies into the training set did not help.** This test used
the first (v1) reply labels: no parent post, and long replies cut to
100 characters (see *Audience replies*). The model has not been
retrained on the v2 labels; only the last comparison below has been
rechecked against them. The same recipe retrained with the 958 Opus-labelled
replies added (767 in training, 191 held out: 20% within each post, so every post is on both sides)
reproduces Opus at 0.874 Pearson with 2.2% flips on the 3,881 held-out
posts, against 0.876 and 2.1% for the posts-only model on the same posts
(0.861 on the combined holdout with the replies). On the held-out replies it
lands at 0.71 Pearson and 64% sign agreement with about 10% flips per
post, which is about what the posts-only model scores on the same kind
of rows (0.72 / 66% on all of them). Reply stance is harder than
post stance for both students -- short, sarcastic, addressed to Trump
rather than about the war -- and a few hundred extra labels do not move
it. Scored over all 98,668 replies the two models agree at 0.89 Pearson
and 73% on sign, and no post's model mean moves by more than 0.06. On the two posts added in
September, whose replies neither model had seen, the mixed model does a
little better against v1 (0.66 vs 0.60 Pearson, 11% vs 14% flips on 267
Opus-labelled replies), but the 95% interval on the gap runs from -0.01
to +0.12: a lean, not a reason to switch. Against the v2 labels on the
same 267 replies the order flips: the posts-only model reaches 0.61
Pearson with 5% flips, the mixed model 0.55 and 7%, and the interval on
the gap (-0.15 to +0.04) again crosses zero. `score_mixed_distilled` is
kept as a column for comparison; `score_opus_distilled` remains the
scorer of record.

**A reply scorer that sees the parent post (2026-10-07).** Against the v2
labels the scorer of record reaches 0.58 Pearson on the 1,157 labelled
replies, but only 0.32 on ceasefire and 0.14 on the June deal: the v2
labels read a reply against the post it answers, and the scorer never
sees that post. `reply-distill --lopo` fine-tuned the published model on
the v2 reply labels, either on the reply alone or on the reply paired with
its Trump post, holding each post out in turn (8 posts, 2 seeds, about an
hour on the 3080). On the held-out posts:

| Post | Scorer of record | Reply only | Reply + post |
|---|---|---|---|
| All 1,157 (pooled) | 0.58 | 0.63 | 0.64 (seeds 0.63-0.65) |
| June deal | 0.14 | 0.38 | 0.62 |
| Ceasefire | 0.32 | 0.55 | 0.70 |
| Hold-off | 0.54 | 0.72 | 0.76 |
| Civilisation | 0.74 | 0.64 | 0.72 |
| Power plant | 0.72 | 0.68 | 0.58 |
| September strikes | 0.77 | 0.65 | 0.70 |
| These fools | 0.52 | 0.75 | 0.58 |
| Hormuz | 0.74 | 0.73 | 0.76 |

Seeing the post fixes the posts where context decides the stance and
costs a little on the plainly hawkish ones; the sign-flip rate stays at
15%. It did not replace the scorer of record. The audience shares are
already unbiased: the Opus correction removes each post's offset, so a
better scorer only narrows the intervals. Measured on the same held-out
predictions, a cross-fitted context scorer would narrow the mean intervals
for the June deal (by about a third), ceasefire (a quarter) and the
hold-off post (a sixth), widen those for the strikes, civilisation and
power-plant posts by a tenth to a fifth, and barely move the pro and anti
shares. That gain did not justify a scorer whose eight per-post fits
aren't kept. The results are in `data/models/reply_ctx_lopo/`.

**The parent-post scorer on the pooled labels (2026-11-23).** The same
recipe, refit on all 11,425 v2 reply labels on ten posts (1,157 on eight
in October), as a cross-fit: for each post, a fit on the other nine
posts' labels (about 10,300) scored that post's replies, into
`score_ctx_crossfit` (`reply-distill --crossfit --variant ctx`, ten
folds, 4 hours on the 3080). Held out, against the Opus labels
(Pearson):

| Post | Scorer of record | Cross-fit, reply + post |
|---|--:|--:|
| All 11,425 (pooled) | 0.57 | 0.68 |
| June deal | 0.06 | 0.79 |
| Ceasefire | 0.32 | 0.78 |
| Hold-off | 0.57 | 0.90 |
| Civilisation | 0.74 | 0.81 |
| Power plant | 0.75 | 0.64 |
| September strikes | 0.78 | 0.78 |
| These fools | 0.42 | 0.58 |
| Hormuz | 0.69 | 0.80 |
| Hegseth (Nov 9) | 0.58 | 0.72 |
| No deal (Nov 12) | 0.58 | 0.77 |

It tracks the labels within a post better on eight posts, level on the
September strikes and worse on Power Plant Day. But its level on a post
it never saw is often far off: its mean is +0.45 and +0.40 on the two
November posts, whose labels average about +0.03, and -0.32 on Power
Plant Day (+0.07). Pooled, its sign agreement (54.9% against 55.9%) and
mean error (0.336 against 0.321) are no better. With nine posts to learn
from, it must guess how a reply such as plain praise reads against a
post it has not seen (the praise rule ties it to the post's direction),
and it guesses the level wrong. So its scores do not compare across
posts, and it is no scorer of record. As the census of the Opus
correction it is better, because the correction removes each post's
offset and how well it tracks the labels within a post sets the
interval: at slope 1, the correction published then, the corrected
mean's interval narrows on nine posts (by 30-45%
on the ceasefire, hold-off, deal and both November posts) and widens on
Power Plant Day (by 6%), and the pooled mean's narrows by 23%; the
pro-war share's narrows on nine (widens by 9% on the September strikes)
and pooled by 21%. It has been that census since Nov 23, and since Nov 25
the correction on it fits its own slope, which is narrower than slope 1
on the same census for every figure on all ten posts
(*Population-level stance*). Against the distilled census at slope 1,
Power Plant Day's mean is now 2% narrower and the September strikes'
pro-war share still 6% wider, the only figure that is. The per-post
results are in
`data/models/reply_lopo_pooled/crossfit_score_ctx_crossfit.json`.

**The reply scores came from an overwritten fit (fixed 2026-09-30).**
`distill --fit-all` and the sweep's final fit both wrote to
`stance_distilled_final_score_opus/`. The replies were scored with the
128-token `distill-opus` fit hours before the sweep's 256-token fit
replaced it in place, so the reply column no longer matched the model
on disk: 0.915 correlation on replies too short to truncate, where any
rerun of the current model reproduces exactly. All 98,668 replies and
Trump's feed are now scored by the current model at its training
length (Trump's stance of record has been Opus 5 since Nov 2); the old
scores are kept as `score_opus_distilled_v0`. The two November posts'
9,070 replies with text were scored by the same model on dkbl1's CPU on
Nov 22, batched by input length (67 minutes, where file order would
have taken about four hours; on 48 posts scored both ways the scores
differ by at most 6.7e-8, `docs/decisions.md`).
The two
fits are about as good against Opus on the 958 older labelled replies
(0.72 vs 0.71 Pearson, v1 labels), and the corrected reply shares, then
weighted by the v1 labels, moved by up to 5 points, inside their
intervals. Scoring at 128 rather than 256 tokens
on its own changes nothing that matters (Trump's phase means by 0.01 at
most). A final model dir is now never overwritten, and scoring reads the
training length from the model's `recipe.txt`.

**Why the teacher had to change.** A check of 497 posts, 71 per tier,
relabelled by Claude Opus 5 shows Haiku and Opus agreeing on most tiers
(0.76 to 0.78 Pearson and 82 to 90% sign agreement on admin, anti-war
MAGA and religious) but not on the pro-war tier: 0.34 Pearson and 24%
sign flips. Haiku scores Mark Levin's vicious attacks on the anti-war
right as anti-war (-0.85) because of their tone; Opus reads them as
hawkish (+0.60). Haiku also marks praise of peace as pro-war (a USCCB
post commending the agreement at +0.70; +0.75 once re-read in full).
This is RoBERTa's failure mode
in weaker form, so Haiku's `maga_prowar` averages were too low, and a
model distilled from Haiku inherits the bias. That is why the dataset
was relabelled with Opus 5 and the scorer distilled from that (*The
relabel*, above).

Artifacts: `data/models/stance_distilled*/` (models, holdout predictions,
metrics), `data/models/sweep*/`, `data/processed/truthsocial_trump_stance.parquet`, `data/processed/teacher_check_claude-opus-5.*`,
`data/processed/teacher_check_trump_claude-opus-5.*` (the Trump-feed
check, since Nov 2 his whole feed), `data/processed/teacher_labels_replies_v2_claude-opus-5.parquet`
and `reply_teacher_check_v2_claude-opus-5.json` (the reply labels and
their v1-vs-v2 report), `data/processed/local_llm_Qwen_*.*`.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; skip on a CUDA box
pip install -e '.[dev,truthsocial]'   # truthsocial brings curl_cffi; dev brings pytest + ruff
```

Credentials live in `secrets.env`, committed encrypted with sops + age
(homelab-infra `docs/secrets.md`; the private key is on dkbl1). Decrypt it
into the working `.env` the code reads:

```bash
# on dkbl1, sops needs the SOPS_AGE_KEY_FILE prefix; .env.new keeps a failed decrypt from emptying .env
( umask 077; SOPS_AGE_KEY_FILE=$HOME/.config/homelab-infra/age.key sops -d secrets.env > .env.new && mv .env.new .env )
```

After a command wrote a value into `.env` (a `ts-login` token), never
refresh: re-encrypt instead, then update the 1Password record and commit
`secrets.env`. Encrypting needs no key file; `secrets.env.new` keeps a
failed sops from emptying `secrets.env` (git ignores the leftover, as it
does `.env.new`); a failed re-encrypt can quote a
line of `.env`, so its output goes into no chat.

```bash
sops -e .env > secrets.env.new && mv secrets.env.new secrets.env
```

A value issued in a browser (the X bearer token, the Truth Social
password, an API key) is not edited in `.env` or `secrets.env`: it goes
into the 1Password record of `secrets.env` first, and the file is
rendered from that. Both orders, and the check that a new X token works,
are in [AGENTS.md](AGENTS.md), *Rotating a credential*.

Without the key, copy `.env.example` to `.env` and fill in credentials:

```bash
cp .env.example .env
# Edit .env with your X API bearer token and (optionally)
# Truth Social credentials and Anthropic API key
```

## Usage

Everything runs through a single CLI:

```bash
python -m src.cli test          # verify X API credentials
python -m src.cli status        # show what's cached vs. missing
python -m src.cli collect       # incremental X fetch (appends new tweets only)
python -m src.cli x-archive fill --estimate  # X holes from full-archive search: plan and price, no call
python -m src.cli collect-truth # incremental Truth Social feed refresh
python -m src.cli ts-login      # login (security code) -> token in .env; prints the handle and code addresses, not the token: paste into no chat
python -m src.cli collect-replies  # fetch replies to tracked Trump posts (needs token)
python -m src.cli analyze       # score all cached data (VADER + RoBERTa)
python -m src.cli analyze --llm # add Claude stance scores (restart-safe)
python -m src.cli visualize     # regenerate all figures
python -m src.cli summary       # stance tables (Opus stance of record by default)
python -m src.cli phases        # war-post stance by tier and phase, with CIs
python -m src.cli event-study   # reply sentiment + event-window analysis
python -m src.cli reply-population  # reply audience's Opus-corrected stance per post
python -m src.cli reply-loyalty     # Opus stance by replier loyalty tier, per post
python -m src.cli reply-crowd       # returners vs one-off repliers; the November change split
                                    #   into accounts seen in both periods and turnover
python -m src.cli run-all       # collect + analyze + visualize + summary (paid X reads; no relabel)
```

`collect` is incremental at the per-account level: each rerun fetches
only tweets newer than the latest cached `created_at` and appends.
Pass `--force` to re-fetch an account's whole window (paid reads): the
re-read merges into the cache by id, so cached posts it doesn't return
(beyond the ~3,200-tweet timeline horizon) stay, and a post whose text
changed has its Opus and topic labels moved to the `*_superseded`
archives and is rescored by `analyze`. To add accounts
or search terms, edit `config/accounts.py` and rerun. `analyze --llm`
skips posts that already have a stance score, so re-running after a
collect only spends tokens on new posts.

## Project structure

```
config/
  settings.py          # paths, budget caps, batch sizes, tier colors
  accounts.py          # X/Truth Social handles organized by tier
  timeline.py          # 171 key events (Jun 2025 - Nov 2026), the six phases (the last
                       #   rolling to ANALYSIS_END), the window
  tracked_posts.py     # specific Trump posts for reply analysis
src/
  cli.py               # Click CLI -- single entrypoint
  collectors/
    x_collector.py     # X API v2, per-account JSONL cache, incremental fetch
    x_archive_fill.py  # X full-archive search fill on collect's 35-hour grid
    truthsocial_collector.py  # Truth Social API + curl_cffi
  analysis/
    sentiment.py       # VADER + RoBERTa + Claude stance scoring
    event_study.py     # reply sentiment + event-window comparisons
  visualization/
    plots.py           # timeline, tier comparison, heatmap, search plots
data/                     # gitignored -- not included in repo
  raw/x/*.jsonl           # per-account tweet caches
  raw/truthsocial/*.jsonl # Truth Social posts + replies
  processed/*.parquet     # scored sentiment data
  processed/figures/*.png # generated plots
docs/figures/             # LLM-stance figures (two are embedded above)
```

## Limitations

- 17 X accounts across 6 tiers is illustrative, not representative.
  The opposition tier is a single account (456 posts with text through
  Nov 21, 52 of them about the war).
- VADER and RoBERTa are valence proxies. Any stance comparison across
  tiers must use `score_opus`; the RoBERTa number for the religious
  tier is actively misleading.
- **The heavy accounts are sampled, not read whole, and not at one
  density.** X's user-timeline endpoint returns only an account's
  latest ~3,200 tweets, and for @WhiteHouse it had returned 8% of X's
  Feb-Oct count (nothing before Apr 9, and posts in only 5 of the Nov 1
  pull's 31 windows). The holes it left were filled on Nov 3 from full-archive search at 5
  posts per 35-hour window for the 11 sampled accounts, the density of
  the Nov 1 pull (see *Data collection*). The stretches the timeline
  returned keep the density they were read at: almost whole in
  February and March for the accounts in the data then, close to
  three-quarters of X's count in April for @RealAlexJones and
  @BarakRavid, and from May 10 to Sep 18 the newest posts of each
  capped two-week slice (the five most prolific were capped at 450 per
  refresh, so their slices hold the last one to three days of each
  fortnight, mostly a weekend, read densely, and the fill's 5 a window
  over the rest). So @marklevinshow holds 99% of X's count for February
  and 10% for June, @LauraLoomer 37% for April and 6% for February. `phases` weights every post the same by default; window weights
  (`--weights design|volume`, since Nov 22) are a check beside it, not
  the record. **Changes between phases for the sampled
  accounts mix shifts in collection density with real change**, and so
  do the means of their tiers: the six accounts read whole are not
  affected themselves, but weigh more in their tiers where the others
  are sampled thinly.
- A few windows hold fewer posts than X counts for them (9 of the
  archive fill's windows, by X's own counts: @SenSanders 3, @SecRubio 2,
  @Pontifex, @RealCandaceO, @USCCB and @mtgreenee 1 each): posts deleted
  since, or ones full-archive search leaves out. Every collect window where the
  timeline had come back short now has an archive pass.
- Retweets are stored cut at about 140 characters (the collector does
  not fetch the original), so their topic flags and Opus labels come
  from that prefix. The long posts once cut at 280 characters have been
  re-read in full (see *Data collection*).
- Search coverage stops at May 12 and has a gap in late April (see
  *Data collection*).
- Truth Social's API may truncate large reply trees. Coverage is
  validated per-post during collection.
- "About the war" has no crisp boundary (a papal appeal for peace that
  names no country; an attack on Tucker Carlson). The war-post flag of
  record is one model's reading: Opus 5's topic class, compared with the
  keyword pattern and the Haiku labels but not checked against people
  (the 1,500-post random arm measured what those filters missed, by the
  same Opus reading). The headline gaps keep their signs and order under all
  four definitions over the whole war; in the standoff alone pro-war
  MAGA's lead over the administration does not, and the levels do not all
  hold. Against the old keyword-or-Haiku default, 13 of 35 tier-phase
  cells move by more than 0.1 (up to 0.31), and the religious tier's late phases are too sparse
  to read under any definition (see *Robustness checks*).
- The sixth phase is open: its cells rest on 20 days and few war posts
  (41 and 44 for the MAGA camps, 31 for the administration, 13 for
  Trump), and each pull adds to them until it closes.
- Trump's war posts are few after April (88 to 101 a phase through
  Aug 17, 57 to Sep 18, 32 in the midterm hold and 13 so far in the
  standoff), so a drop of up to
  about 0.3 from April can't be ruled out in the talks phase or the
  midterm hold, and the two other Opus readings find a dip in the talks
  phase that score_opus does not (see *Robustness checks*).
- Nothing is checked against human coders. Opus is the reference for
  every stance number, and its prompt for posts asks for sentiment on a
  negative / anti-war to positive / pro-war scale (see *Sentiment
  scoring*); the reply prompt asks for a position on the war instead.
- The corrected reply shares rest on how the labelling prompt defines
  stance: the first and the current Opus label sets agree at only 0.55
  Pearson on the same replies, and the current set's praise rule decides
  the deal post's lean (anti-war 46% with it, 19% without, on the
  replies both prompts label) and moves
  TRUMP STRAIT's pro-war share by about 18 points. On one post, "These
  fools", Opus 5 and Opus 5.5 disagree sharply (14% anti-war against
  49%), and neither is checked against people (see *Audience replies*).
- Repliers are not voters or followers: the 101,376 replies with text
  come from 65,051 accounts, and the loyalty tiers rest on each
  account's bio and age on Nov 1. The high-loyalty tier is small (3,645
  repliers, 701 of the labelled draws).
- The reply posts are ten picked posts, not a sample of Trump's posts.
  The two November ones were picked by a rule fixed in advance, and
  their audiences turned out mostly neutral on the war, which pulls the
  pooled shares toward neutral (see *Audience replies*).
- In `reply-crowd`, a returner is an account that replied to another of
  the ten tracked posts, not to another Trump post: replies to his other
  posts were not collected, so a one-off replier may reply to him often.
- Accounts seen in both periods replying differently to different posts
  is not a change of mind. Their November replies answer posts that were
  mostly about other things, and the post's effect and any change of mind
  cannot be separated. Nor can the split say why the groups differ, or
  anything about Truth Social users or voters.
- This is observational sentiment tracking, not causal inference. Event
  overlays show correlation, not causation.

## Cost

About $186 through Oct 6 (central estimate from the run logs and batch
results: X $113.10, Anthropic about $72.8, AWS about $0.07), plus $15.30
on Nov 1-2, $73.42 for the Nov 2 label jobs, $40.45 on Nov 3 (the X
archive fill and the labels for its posts) and about $14.2 on Nov 22
(the refresh to Nov 21 and the two November reply posts), so about $329
in all.
Where a line below says "about", it is an estimate, not a metered
figure.

- **X** ($0.005 a post read, $0.010 an account lookup): collection
  through Apr 20 (9,477 tweets) about $47 and the May 10/12 refresh
  (about 4,500) about $22, both from row counts at $0.005, so floors
  (re-fetches and lookups then were not recorded); the Sep 18 refresh
  $28.33 (5,631 tweets and 17 lookups); the Oct 4 full-text re-read
  $14.90 (2,980 posts returned of 2,981 asked for); on Nov 1-2, $11.91:
  the Nov 1 pull $9.92 (1,949 posts and 17 lookups), the full-archive
  probe $0.10 and the `x-counts` post counts $1.89; on Nov 3, $26.64
  for the full-archive fill (5,328 posts returned: a $0.19 pilot and
  $26.45 for the run; search/all requests are free); on Nov 22, $5.18:
  the pull about $4.54 (875 posts and 17 lookups, from the row counts),
  `x-counts` $0.17 (17 requests) and the archive fill $0.47 (94 posts).
- **Anthropic, to Oct 6**: Haiku stance about $15 through April
  (unsourced) and $2 on May 12 (672k input + 267k output tokens,
  from the console). September: about $3 for the Haiku refresh, about
  $31 for the Opus 5 relabel of 19,457 posts (Batch API; no usage was
  kept), $3.70 for Haiku topic labels on 22,197 posts (Batch, metered),
  about $2.65 for the first (v1) Opus reply labels on 958 replies
  (direct), and about $1.61 for the 497-post teacher check, plus about
  $2.4-3.0 for a first teacher-check run that crashed after all 497 Opus
  calls and was never counted. Sep 30: about $0.90 for Haiku stance on
  300 sampled replies and Opus labels on 267 (direct) and about $0.14
  for Haiku topic labels on 838 posts (Batch). Oct 4-6, by Batch API:
  $5.04 to relabel 2,575 re-read posts with Opus 5, $0.62 and $0.023 for
  Haiku topic labels on 2,890 and 126 posts, $2.10 for the v2 Opus reply
  labels on 1,141 replies (plus a $0.07 direct pilot on 16), and $0.70
  and $0.035 for the Opus check on 400 of Trump's posts and its refill;
  Haiku stance on 2,571 re-read posts about $1.5-2 (direct, not
  metered).
- **Anthropic, Nov 2**: $3.39 by Batch API, metered: $2.90 to label the
  1,903 new posts with text with Opus 5 and $0.49 for Haiku topic labels
  on 2,666 (those 1,903, Trump's 672 new posts and the 91 link shares
  resubmitted on every run). Anthropic spend from November 2026 on, this included, is
  covered by a monthly API credit that comes with the author's Claude
  plan.
- **Anthropic, Nov 2 label jobs**: $73.42, metered from each collect's
  billed usage, by Batch API unless marked direct: Opus 5 on Trump's
  whole feed $5.07 (2,822 posts); reply labels without the praise rule
  (v2b) $2.24 (1,157 replies); Opus reply categories with the parent
  post (cat-v2) $2.87 (a $0.11 pilot and $2.75); the fresh reply draws
  $17.06 (7,995 replies); the stance-topic prompt $8.77 (a $0.14 direct
  pilot and $8.62 for 6,375 posts); the Opus 5.5 second rater $10.59
  (posts: a $0.17 direct pilot and $8.03; replies: a $0.12 pilot and
  $2.26); the no-handle subsample $4.21 (a $0.13 direct pilot and
  $4.08); and the topic census $22.63 (16,047 posts in six parts).
- **Anthropic, Nov 3**: $13.81 for the archive fill's posts, by Batch
  API, metered from each collect's billed usage: the Opus 5 relabel
  $7.05 (4,575 posts), Haiku topic labels $0.78 (4,671), the
  stance-topic prompt on the 1,024 new war candidates $2.00, and the
  topic census on the other 3,551 $3.97 in two parts ($2.29 and $1.68).
  Two relabel calls resent and the one Trump post resent (a direct
  call, 222 input and 87 output tokens) came to about $0.00.
- **Anthropic, Nov 22**: about $9.0, by Batch API unless marked direct,
  metered from each collect's billed usage unless marked "about": Opus 5
  on Trump's 494 new posts with text $1.10; the Opus 5 relabel of the
  928 new X posts with text about $1.51; Haiku topic labels about $0.23
  (1,596 posts); the stance-topic prompt on 180 new war candidates $0.28
  and the topic census on 1,242 posts $1.75; v2 reply labels on the
  November posts' 273 first draws $0.47 and on their 2,000 fresh draws
  $3.40 ($2.26 and $1.14); Haiku stance on about 340 sampled replies
  (direct, not metered) about $0.3.
- The Batch API's half price saved about $43 against direct calls
  through Oct 6, and $3.39 more on Nov 2 before the label jobs. S3
  backup is about $0.07 to date. Truth Social API access is free,
  including the Oct 6 re-read of 1,820 of Trump's posts, the feed
  refreshes to Oct 31 and Nov 22 and the 9,741 replies to the two
  November posts. The Nov 23 cross-fit (4 hours on the homelab's GPU)
  and `reply-crowd` cost nothing.
