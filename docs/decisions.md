# Decisions

Newest first: what was decided, why, and what was rejected. The numbers
behind the stance-model entries are in README *Stance-model experiments* and
[k8s/README.md](../k8s/README.md).

## 2026-12-05: The JSON prompts of record keep their "reasoning" field and lenient parser

A prompt audit (`/claude-api prompt-audit`) flagged two patterns in the
labelling prompts: the `"reasoning": "<one sentence>"` field, which Claude
Opus 5 and 5.5 may refuse as reasoning extraction, and "Respond with ONLY
valid JSON" with `parse_llm_json` where structured outputs
(`output_config.format`) would guarantee the shape. Neither changes.

- No refusal in the records: 0 in 58,451 stored Opus answers to prompts with
  the field (52,369 on claude-opus-5, 6,082 on claude-opus-5-5); every stop
  reason is `end_turn`, and the 6,044 raw downloads that keep `stop_details`
  have it null.
- The field's one cost: 7 answers (0.012%) that broke on an unescaped quote
  in the sentence, all resent and labelled. The field comes after the answer
  in every prompt, so it cannot shape the label, and nothing reads it.
- Every open job extends a series of record and must resend its prompt word
  for word: `relabel` and the Trump check (`llm_prompt`, score_opus),
  stance-topic and its census (`post-stance-topic-2026-11-02`, topic_opus),
  topic-label (`topic_prompt`). `relabel` and topic-label record no prompt
  version, so an edit or an added format there would mix the series
  silently; adding `output_config.format` changes the request under an
  unchanged version too.

For the first new prompt the owner approves (its own job, file, caps and
pilot): a new `*_PROMPT_VERSION`, a `"reason"` field in place of
`"reasoning"` (last, unless reasoning before the answer is chosen on
purpose and recorded here), and a JSON schema sent as
`output_config.format` bound to that version in every request builder
(`score_prompt`, `build_batch_requests`, `_direct_caller`), recorded in the
batch state so old batches never count as measured for it. Its estimate
must price the schema's extra input tokens, and structured-output support on
the job's model is checked with a pilot first. Rejected: renaming the field
in the prompts of record, and applying the format only to the open jobs
(both break comparability).

## 2026-11-25: The reply correction fits its own slope (GREG)

- **Decision (the owner's call, approved 2026-11-25):** the published
  corrected reply figures are `reply-population`'s `greg_*` columns
  (`settings.REPLY_POPULATION_ESTIMATOR = "greg"`), not the slope-1
  `assisted_*`. This closes the question the 2026-11-23 entries left open.
- **The estimator:** per (post, RoBERTa bucket), the Opus labels' mean plus
  slope times (the census column's mean over the bucket - its mean over the
  draws), weighted over the post's buckets. The slope is fit per post by
  weighted least squares, pooled within its buckets, and refit in every
  bootstrap replicate, on the same resamples and finite-population
  correction as the other columns. The mean is regressed on the column; the
  shares jointly on its pro and anti bands, so they sum to 1. Slope 1 gives
  `assisted_*`, slope 0 the direct `opus_*`. A bucket with under
  `REPLY_GREG_MIN_BUCKET_DRAWS` (10) draws would stay out of the slope fit
  (the smallest real one has 157). The ALL row is the posts' estimates
  weighted by size. It reuses `reply-crowd`'s slope code
  (`reply_crowd.population_greg`; commit 5c88e4f, off by default).
- **Evidence** (`reply_population_score_ctx_crossfit_v2.csv`, four figures
  on ten posts, 95% interval widths):
  - Wider than direct: `assisted` in 18 of the 40 cases (mean 1, pro 4,
    anti 6, neutral 7; worst ceasefire's anti-war share, 37% wider, and
    hold_off_attack's, 27%), `greg` in one (massie_hegseth's pro-war share,
    0.0445 against 0.0428, by 0.0017). On ALL, `assisted` was wider for the
    anti-war (11%) and neutral (3%) shares; `greg` is narrower for all four
    (mean 35%, pro 18%, anti 7%, neutral 8%).
  - `greg` against `assisted`: narrower in all 40, by 3-27% on the mean,
    1-11% pro, 3-30% anti, 1-15% neutral; ALL by 7%, 10%, 16% and 10%.
  - Estimates: none leaves its `assisted` interval. The largest moves are
    deal_complete's anti-war share (48.74% to 47.84%, -0.90 points) and
    massie_hegseth's mean (+0.0381 to +0.0311, -0.0071). The largest gap to
    the direct estimate on a share falls from 1.4 points (deal_complete
    anti) to 0.7 (massie_hegseth anti).
- **What it changes:** README's population table and every corrected reply
  figure quoted from it, and export-web's replies.json with the dkweb
  post's reply numbers. ALL (assisted -> greg): mean +0.101 [+0.093,
  +0.108] -> +0.101 [+0.094, +0.107], pro-war 42.6% [41.8%, 43.4%] ->
  42.7% [42.0%, 43.4%], anti-war 27.6% [26.7%, 28.5%] -> 27.4% [26.7%,
  28.2%], neutral 29.8% [29.0%, 30.8%] -> 29.9% [29.1%, 30.7%].
  deal_complete: pro-war 25.4% -> 25.5%, anti-war 48.7% -> 47.8%.
  hold_off_attack: pro-war 68.5% -> 68.5% (68.53 -> 68.47, so 69% -> 68%
  rounded), anti-war 11.2% -> 11.7%. No published sign or lean changes.
  Against the figures published before 2026-11-23 (distilled census, slope
  1), one estimate is outside its interval of then: trump_strait's mean,
  +0.126 against +0.106 [+0.091, +0.123].
- **What it does not change:** the labels, draws, census
  (`REPLY_POPULATION_COL`) and direct columns; `assisted_*` stays in the
  CSV. The first-draw, v2b and distilled-census files, and the corrected
  figures README quotes from them (v2b's corrected shares, the first draws
  against the pooled ones), were computed at slope 1 and stay as they are;
  the paired v2 - v2b differences are the labels alone. `reply-loyalty`
  (direct) and `reply-crowd` (direct, with its own GREG check) do not move.
- **In the code:** the setting's default moved from "assisted" to "greg"
  and the two tests that pinned it were updated:
  `test_published_reply_estimator_is_the_one_the_owner_set`
  (tests/test_inference.py) and
  `test_replies_json_takes_the_estimator_of_record`
  (tests/test_web_export.py).
- **Rejected:**
  - keeping slope 1: wider than the labels alone in 18 of 40 cases, so the
    census made those figures worse;
  - publishing the direct estimates only: the labels alone are unbiased, but
    their interval is wider than `greg`'s in 39 of the 40 cases (ALL's
    mean by 53%);
  - a GREG for the published first-draw history: those files are kept as
    published, each compares two draw or label sets on one estimator, and
    the first draws leave at most 50 a bucket for the slopes.

## 2026-11-23: The owner's calls on the reply figures and the post

The owner's calls, made the same day on the questions the two entries
below and the 2026-11-22 entries left open: the agent's three
recommendations, taken as put.

- **The published reply figures move onto the cross-fit scorer.**
  `settings.REPLY_POPULATION_COL = "score_ctx_crossfit"` is the census
  column of `reply-population`'s model-assisted correction (the corrected
  figures of record), the population of `reply-loyalty` and `reply-crowd`
  (and the census of `reply-crowd`'s GREG check), and export-web's
  replies.json; every one of them defaults to it, and `--col` still picks
  another. Same estimates, narrower intervals: across the ten posts the
  corrected mean is +0.101 [+0.093, +0.108] against +0.100 [+0.091,
  +0.110], pro-war 42.6% [41.8%, 43.4%] against 42.7% [41.6%, 43.7%],
  anti-war 27.6% [26.7%, 28.5%] against 27.4% [26.3%, 28.3%]. No post's
  estimate moves outside its old interval; the largest moves are
  civilisation_dies' mean (-0.098 to -0.077), ceasefire's (+0.252 to
  +0.229) and deal_complete's anti-war share (46.3% to 48.7%). Output:
  `reply_population_score_ctx_crossfit_v2.csv`; the distilled-census
  file stays as history, and so do the first-draw and v2b files run on
  it (each compares two draw or label sets on one census). `reply-loyalty` does not
  move (the population is the same replies): +0.128 [+0.08, +0.17]
  pooled, +0.118 [+0.06, +0.17] within posts. `score_opus_distilled` keeps
  its other roles: the reply scorer whose own reading the README's
  *Model stance* column shows, `score-distilled`'s default, and Trump's
  feed under `--score`.
- **What it costs.** A reply with text and no score in the column now
  refuses the run (`inference._reply_frames`; it used to be left out
  with a warning, which weights its post's other replies up for it). Two
  cases:
  - New replies to a tracked post, with no new labels: `sync-data.sh
    push` (the PVC must hold them), then the `reply-crossfit-ctx` Job on
    dkbl2's GPU, which refits that post's fold and rescores its replies
    whole (about 24 minutes), then `sync-data.sh pull`, before
    `reply-population`, `reply-loyalty`, `reply-crowd` or export-web.
  - A new tracked post, or any new v2 or v2-fresh labels: every fold's
    training rows change. The column's record names the rows it was fit
    on (`n_rows`, `rows_sha`), so `score_ctx_crossfit` refuses the new
    fit; refitting one post's fold alone would leave the other posts'
    fits without the new labels. It takes a full cross-fit into a new column (4 hours
    for ten folds, longer with more), and moving `REPLY_POPULATION_COL`
    to that column changes the published census: the owner's call. The
    labels themselves are paid (*Ask first*).

  The GPU namespace is deleted between experiments, so each such refresh
  revives it (AGENTS.md *Where things run*). The test stubs carry no cross-fit
  column, so the tests set the column back to `score_opus_distilled`
  (`tests/conftest.py`).
- **The slope-1 assisted estimator is still the owner's call** (settled
  2026-11-25, above). The reply-crowd entry below recorded that its intervals were wider than
  direct (the labels alone) on five posts and left the fix (GREG, or
  direct only) to the owner. It was not among the three recommendations
  taken today, so it stays open (docs/STATUS.md *Open*). On the cross-fit
  census the assisted interval is still wider than direct on one post's
  mean (massie_hegseth, by 0.0002), four posts' pro-war shares (by up to
  0.006), six posts' anti-war shares and the ALL row's (ceasefire 37%
  wider, hold_off_attack 27%, deal_complete and power_plant_day 14%,
  trump_strait 7%, civilisation_dies 5%; ALL 11%) and seven posts'
  neutral shares and the ALL row's (by at most 0.003). The README quotes
  those anti-war intervals (ALL 28% [27%, 28%], civilisation_dies 45%
  [42%, 48%]).
- **The reply-crowd finding is published** (README *Audience replies*,
  *Who came back in November*, and the dkweb post). The entry below is
  approved as written: the late phase, the all-earlier base, the
  post-stratified direct estimator and the reply weight as the record.
  P2 leads (the change in the no-side and pro-war shares from the eight
  earlier posts to the two November posts, split into accounts seen in
  both periods and turnover), and P1 comes second (returners against
  one-off repliers on the same post, within posts, mean and pro-war). The
  wording keeps the entry's limits: "accounts seen in both periods",
  never "the same people"; "took no side on the war (the November posts
  were mostly about other things)"; never that anyone changed their mind
  or softened, or that a new crowd drove anything; the split of the mean
  is "not measurable"; design and account-cluster intervals side by
  side; and the text ends with the change-of-mind caveat. GREG on
  `score_ctx_crossfit` stays a check (the entry's default). The paid
  labels it listed are not approved.
- **The post** (dkweb `src/content/blog/iran-war-stance/index.mdx`): dated
  2026-11-23, the day it was brought up to date. It has never launched, so
  it carries no update note. Its description stays as it is. The
  decomposition chart stays on "midterm hold"
  (`settings.WEB_DECOMPOSITION_PHASE` unchanged). The draft branch
  `iran-post-phase6` merges to dkweb `main`, which is behind Cloudflare
  Access. Launch stays the owner's step.
- **Rejected:**
  - keeping the published figures on the distilled census, with wider
    intervals and no gain in the estimates;
  - leaving a reply with no cross-fit score out with a warning, as
    before;
  - dating the post 2026-11-02 with an update note, since it never
    launched.

## 2026-11-23: The reply scorer retrained on the pooled labels: a better auxiliary, not a calibrated scorer

- **What ran:** the parent-post reply scorer (`reply-distill`, variant
  `ctx`, the 2026-10-06 recipe unchanged) cross-fitted on the whole v2
  label set, the stance sample's labels and the fresh draws' (11,425 Opus
  labels on ten posts, against 1,157 on eight on 2026-10-07): per post, a
  fit on the other nine posts' labels scored that post's replies into
  `score_ctx_crossfit` (`reply-crossfit-ctx` on dkbl2's 3080, 4 h 1 min,
  ten folds of ~10,300 labels; free). Every reply with text is scored
  (101,380); held-out agreement per post is in
  `data/models/reply_lopo_pooled/crossfit_score_ctx_crossfit.json`. The
  owner asked what the GPU could do and said go; the agent chose this run.
- **Held out, against the Opus labels** (Pearson, new vs the published
  `score_opus_distilled`): higher on eight posts (deal_complete 0.79 vs
  0.06, ceasefire 0.78 vs 0.32, hold_off_attack 0.90 vs 0.57,
  massie_hegseth 0.72 vs 0.58, no_deal_needed 0.77 vs 0.58), level on
  strikes_resume_sep (0.78), lower on power_plant_day (0.64 vs 0.75);
  pooled 0.68 vs 0.57. But its level on a post it never saw is often far
  off: mean prediction +0.45 and +0.40 on the two phase-6 posts, whose
  mean label is about +0.03; -0.32 on power_plant_day (+0.07). Three-way
  sign agreement (54.9% vs 55.9%) and mean error (0.336 vs 0.321) are no
  better pooled. With nine training posts it must guess how a reply such as
  plain praise reads against an unseen post (the v2 praise rule ties it to
  the post's direction), and it guesses the level wrong. It ranks replies
  within a post well; its scores do not compare across posts.
- **As `reply-population`'s auxiliary** (the Opus-label correction removes
  any level offset, so only interval width changes): the assisted mean's
  95% interval is narrower than the published one on nine posts (by 30-45%
  on ceasefire, hold_off_attack, deal_complete, massie_hegseth and
  no_deal_needed) and wider on one (power_plant_day, +6%); ALL 23%
  narrower. The pro share's is narrower on nine (wider on
  strikes_resume_sep, +9%); ALL 21% narrower. Against direct (the labels
  alone): the published scorer's assisted interval is wider on five posts
  for the mean and eight for the pro share; the cross-fit's on one for the
  mean (massie_hegseth, by 0.0002) and four for the pro share (by up to
  0.006). The estimates agree (ALL mean +0.100 vs +0.101, pro 42.7% vs
  42.6%). Output:
  `reply_population_score_ctx_crossfit_v2.csv`; the published
  `reply_population_score_opus_distilled_v2.csv` is untouched.
- **Decision:** `score_opus_distilled` stays the reply scorer of record and
  the published reply figures stay on it. `score_ctx_crossfit` is recorded
  (`reply_sentiment_columns.json`, `crossfit: True`) and may be weighted by
  `reply-population --col` and used as `reply-crowd`'s GREG check. Moving
  the published assisted figures onto it (narrower intervals, same
  estimates) is the owner's call. Never compare its raw scores across posts
  or use them for a group contrast or a person-level panel: the per-post
  offsets above.
- **Rejected:** a second seed or the `text` variant (no published figure
  turns on them); per-post calibration of the column on the post's own
  labels (in-sample for the correction it would feed); retraining with
  accounts held out (only an assisted panel would need it, and the panel
  takes no column).

## 2026-11-23: Reply crowd split (`reply-crowd`)

This is the agent's design, built and run read-only. Nothing from it is
published: whether to publish, the wording and the headline rows below are
the owner's calls (still to approve), and so is everything in *Owner's
calls* at the end.

- **Question:** between the eight earlier tracked posts and the two phase-6
  posts, did the reply audience's stance move because the same accounts
  replied differently, or because a different crowd replied? And on the
  same post, do returning accounts differ from one-off ones?
- **Definitions:**
  - An account is `account.id` (`inference.replier_key`, lifted out of
    `replier_tiers` with its behaviour unchanged). Group membership comes
    from every collected reply, textless ones included, over the tracked
    posts with replies; groups from the replies with text only are a
    robustness row. Groups are census attributes, never a label or a score.
  - **R1:** a *returner* replied to at least one other tracked post (earlier
    or later), a *one-off* to none: "returner" means another of the ten
    tracked posts, not another Trump post.
  - **R2:** the late side is the tracked posts dated in
    `settings.REPLY_CROWD_LATE_PHASE` ("midterms, standoff"), the base the
    posts of every phase before it (never `PHASES[-1]`). *Both* accounts
    replied to a base post and a late post, *earlier_only* and *late_only*
    to one side; recomputed for each base.
  - The unit is the reply (a_i = 1), the published estimand;
    `--per-account` (each account once per post) is a robustness check.
    Outcomes: the mean label and the pro / anti / neutral shares (the
    `STANCE_BAND` bands), neutral written as "took no side on the war".
- **Estimator of record:** the v2 labels of the random draws, first and
  fresh pooled (the 81 non-random labels excluded), post-stratified by
  group inside each (post, RoBERTa bucket) cell on the known census cell
  totals. A domain with a cell of 1 to 14 draws
  (`REPLY_CROWD_MIN_CELL_DRAWS`) collapses to the Hajek ratio over its
  buckets (counted); a cell with population and no draw makes the domain
  NaN, named (in the log), never renormalised: a within-posts average
  with a NaN post is NaN. A domain under
  `REPLY_CROWD_MIN_ACCOUNTS` (20) accounts is suppressed (NaN) in every
  output and counted in its rows' `suppressed_domains`.
  A GREG with an estimated slope on the census `--col` score is a check
  (the mean on the score; the pro / anti / neutral shares together on the
  score's pro and anti bands, one slope matrix, so they sum to 1):
  if it and direct differ by more than direct's half-width, or in sign, on
  a headline term, the direct figure is reported and the disagreement
  noted. A column fit on the reply labels that is not a cross-fit is
  refused, as in `reply-population`.
- **The split (R2):** post-standardised (each period's posts weighted by
  size, shared by every term) with *both* as the anchor:
  change = same_accounts + turnover exactly, in every replicate (a run-time
  assert). Beside it: the post-mix term the standardising removes, a
  difference-in-differences row (both-period accounts' gap to the rest,
  late minus earlier; also scaled by each post's label SD), every
  ordered pair of posts split the same way on the accounts that replied to
  both, the noise-corrected RMS of each term over the pairs of a kind (the
  reference), and a phase 1 -> phase 4 benchmark with no phase-6 post in
  it.
- **Intervals:** one replicate-weight matrix (the stratum resample with the
  finite-population correction, as `_weighted`, with an rng stream per
  post keyed by its place in `TRACKED_POSTS`) serves every estimate, so
  identities and contrasts hold replicate by replicate; percentile
  intervals. An account-cluster bootstrap (a Poisson(1) weight per
  account, shared across posts) is quoted beside any sentence about
  accounts; a no-FPC row covers label noise.
- **Headline rows, fixed now and post hoc (previews were seen):**
  - **P1:** R1 within posts (each post's returner minus one-off gap,
    averaged by post size), mean and pro.
  - **P2:** R2 on the all-earlier base, neutral and pro: change,
    same_accounts, turnover.
  - Context, not headline: the reference RMS by kind and the benchmark.
    Everything else is descriptive; a per-post claim needs its own interval
    to exclude 0, with Holm across the posts quoted.
- **Disclosure:** scratch previews were seen before this entry: point
  estimates, 200-replicate intervals and matched-pair figures, and then one
  200-replicate run of the command itself (2026-11-23). So the headline rows
  are post hoc, though fixed here; the matched pairs are not primaries (all
  pairs are shown). The scratch numbers are never published.
- **What it cannot separate:**
  - Change of mind from the post. A stance is seen only as a reply to a
    post, and the two phase-6 posts are mostly domestic, so
    "same_accounts" is the post effect plus any change of mind. Never
    write that anyone changed their mind, softened or turned.
  - Cause. The split is accounting with *both* as the anchor, not
    attribution: never "a new crowd drove it".
  - Literal sameness: on each post *both* is the both-period accounts that
    replied to that post, by reply; only the pair rows fix the account set.
  - Why groups differ (loyalty, activity, account age, survival to
    collection), anything about Truth Social users, voters or "the base",
    person-level switching rates, and any group contrast from census model
    scores. The mean's split is expected to be inconclusive (pro and anti
    fall together).
- **Robustness (same run, `reply_crowd_robustness_<col>_v2.csv`, reply
  weights whatever `--per-account` says):** no collapse (every cell
  post-stratified, `MIN_CELL` 1), hajek
  (ratio domains with estimated shares; at replicate 0 its post means are
  `reply-population`'s `opus_*`), the GREG check, per account, account
  cluster, no FPC, status on text, first and fresh draws apart, excluding
  accounts created after the base's first post, heavy repliers (5+ text
  replies on a post), and duplicate-text accounts, equal post weights,
  leaving out each earlier post, each earlier phase as the base, the near
  base (phases 3 and 4), the benchmark, loyalty-standardised R1, and side
  balance (levels only, with the praise-rule flag). None left out.
- **Rejected:**
  - Lean or side balance as a primary outcome (the praise rule moves it).
  - Transition tables, a kept-side share and switching rates (regression to
    the mean and label noise); the panel is one exploratory line.
  - The unweighted panel; the slope-1 assisted (difference) estimator,
    which widens intervals on several posts; an assisted panel under the
    leave-one-post-out cross-fit (a labelled pair is in the sample exactly
    when the account's other label trained the fold).
  - Two-way fixed effects (period is collinear with the phase-6 post
    effects) and alternative anchors (Griliches-Regev): the split is stated
    as accounting only.
- **Also recorded:** `reply-population`'s published `assisted_*` intervals
  (the slope-1 difference estimator) are wider than its direct ones on five
  posts. That weakness predates this command; changing it would move the
  published reply intervals, so it is the owner's call.
- **Owner's calls:** approve this entry (the late phase, the all-earlier
  base, P1 and P2, the post-stratified direct estimator and the reply
  weight as the record); whether GREG on `score_ctx_crossfit` becomes the
  record once that column is recorded (default: it stays a check);
  publishing and wording on the dkweb draft branch; the `reply-population`
  assisted fix; and any paid labels for it (a praise-rule check on the
  phase-6 first draws, a label retest, a census of the both-period
  accounts' earlier replies), each a new job with its own caps and file
  that never joins `reply-population` or the v2 set.

## 2026-11-22: The reply figures are ten posts, 11,344 labelled draws

- **Decision (the user's call, 2026-11-22):** the reply basis is the ten tracked posts
  (the eight of 2026-11-02 and the two phase-6 posts, which joined under
  the reply-post rule the owner fixed, *Phase 6* below), first and fresh
  random draws pooled under the v2 labels (claude-opus-5):
  11,344 labelled draws, 1,344 first (50 per sentiment bucket per post,
  those with text) and 10,000 fresh (1,000 per post). It replaces the
  eight-post basis of 9,071 (1,071 + 8,000) published on 2026-11-02.
  `reply-population`'s ALL row, `reply-loyalty`'s pooled and within-post
  rows and export-web's replies.json (on dkweb's draft branch) cover the
  ten. The user chose the rule's two posts knowing they change the
  published basis (the question put to them said so); dkweb `main` keeps
  the eight-post basis until the draft branch is merged.
- **Why:** the reply analysis follows the war into phase 6 with posts
  picked by a rule fixed before any reply was read, so they join as
  picked, whatever their audiences turned out to be; every pooled figure
  then rests on one basis. The eight posts' own rows are unchanged, so
  the eight-post figures stay comparable beside it.
- **The two posts:** picked by the rule fixed before any reply was
  collected or read (*Phase 6* below): the two most-replied Trump posts
  dated Nov 2-21 whose current stance-topic label is `iran_war`, reply
  counts from the 2026-11-22 feed pull. `massie_hegseth` (Nov 10 01:36 UTC,
  the evening of Nov 9 in Washington; 4,895 replies at the pull, 4,869
  collected, 99.5%) and `no_deal_needed` (Nov 12; 4,888, 4,872 collected,
  99.7%). Next in line were the Nov 16 post attacking 60 Minutes over its
  Iran report (4,697 replies) and the Nov 6 post saying Israel "WOULD NOT
  EXIST TODAY" but for him (4,548) (sources in
  docs/timeline_candidates_2026-11-01_to_2026-11-22.json).
  Each post got the first draws' design (150: 50 per sentiment bucket,
  with Haiku stance on them; v2 labels on the 273 of the two posts' 300
  with text) and 1,000 fresh draws (frozen in
  `reply_sample_draws_fresh.parquet`, labelled `v2-fresh` one post at a
  time under `REPLY_FRESH_MAX_CALLS` / `REPLY_FRESH_MAX_USD`, raised to
  10,500 and $25 as approved the same day).
  Every reply batch was deleted on the API at its collect.
- **What moves:** only the pooled rows. The eight posts' own rows do not
  move (their draws and labels are as they were), so the ALL row changes
  because two posts joined it: corrected mean +0.11 [+0.10, +0.12] -> +0.10
  [+0.09, +0.11], pro-war 45% [44%, 46%] -> 43% [42%, 44%], anti-war 29%
  [28%, 30%] -> 27% [26%, 28%] (30% neutral, Opus direct). Loyalty, high
  minus low: +0.145 [+0.10, +0.20] -> +0.128 [+0.08, +0.17] pooled, +0.125
  [+0.07, +0.18] -> +0.118 [+0.06, +0.17] within posts; 65,051 repliers
  (60,852), the high tier 3,645 (3,330) with 701 labelled draws (523).
  `LOYALTY_REFERENCE_DATE` stays 2026-11-01, so 149 replies from 128
  accounts created after it count as age 0.
- **The two audiences:** mostly neutral on the war. `massie_hegseth`:
  corrected +0.04 [+0.02, +0.06], 29% [27%, 32%] pro-war, 8% [6%, 10%]
  anti-war, 62% neutral (Opus direct). `no_deal_needed`: +0.03 [+0.02,
  +0.05], 12% [10%, 14%] pro, 5% [3%, 8%] anti, 82% neutral. The eight
  earlier posts run 12% to 49% neutral. Why: both posts are mainly
  domestic politics with Iran in a line. The first attacks Rep. Thomas
  Massie for trying to impeach Hegseth and cites "TWO VICTORIES, Venezuela
  and Iran"; the second moves Vance off Iran to crime in Democrat-run
  states and closes "We don't need a deal with Iran". The rule reads the
  post's Opus topic label, not what its repliers argue about, and the v2
  prompt asks each reply for a position on the war, which most of these
  replies do not take. In tone they are as negative as most (RoBERTa
  -0.39 and -0.36, 64% and 61% critical, more negative than five of the
  eight earlier posts, which run from +0.20 to -0.50): tone, not stance.
- **Rejected:** keeping the eight-post ALL row as the headline with the two
  posts beside it (one basis for every pooled figure);
  swapping either post for one whose audience argues about the war (that
  picks posts by their replies after reading them, which the rule fixed
  in advance exists to prevent).

## 2026-11-22: Distilled scoring batches by input length; no GPU, no retrain

- **Decision:** `stance_local.score_with_distilled` sorts the texts it
  scores by input length (the text, plus the parent post where there is
  one) before cutting batches, and writes each score back to its own
  index. The two new posts' 9,070 replies with text were scored with the
  scorer of record (`stance_distilled_final_score_opus` into
  `score_opus_distilled`, 256 tokens) on dkbl1's CPU, torch capped at 2
  threads, batch 16: 67 minutes. The GPU path (namespace, PVC,
  `sync-data.sh` push and pull) was not revived: the user asked whether
  the GPU would be faster, and the agent chose the CPU fix (below).
- **Why:** a batch pads to its longest input. In file order a few long
  replies padded most batches: for these 9,070 (a median of ~29 tokens, a
  p90 of ~109) that was 3.7 times the padded work, about 4 hours on this
  CPU. Padding is masked, so the order changes nothing beyond float noise:
  on 48 Trump posts the largest difference from the file-order scores was
  6.7e-8 (a one-off check; a test in tests/test_stance_local.py pins the
  length-sorted batching and that each score lands on its own index). At
  about an hour on the CPU, reviving the GPU Job (build, deploy, PVC, sync
  both ways, outside quant's windows) would have cost more than it saved.
- **Drift check, no retrain:** on the fresh draws, `score_opus_distilled`
  against the v2-fresh Opus labels: `massie_hegseth` 0.580 Pearson (4.5%
  sign flips, mean bias +0.032), `no_deal_needed` 0.584 (2.0%, -0.008),
  the eight older posts pooled 0.574 (15.2%, -0.014); on all 1,430
  sampled replies with v2 labels 0.575, where the 2026-10-07
  leave-one-post-out check had 0.58. It over-calls pro-war on the new posts
  as on the old (45% against Opus's 30%, 30% against 12%), the known bias
  `reply-population` corrects with each post's own Opus labels. Nothing
  says the November replies are outside its range: the scorer of record
  stays, with no refit.
- **Rejected:** reviving the GPU Job for 9,070 replies (slower end to end than the sorted CPU run);
  a retrain or refit on the new labels (a new model is a new column over
  every reply, and a `stance_distilled_final*` dir is never overwritten).

## 2026-11-22: The archive-fill cap is lowered to what was billed plus the approval

- **Decision (the owner's approval, 2026-11-22):** `X_ARCHIVE_FILL_MAX_USD`
  goes from $32 to $27.64: the $26.64 the 2026-11-03 fill runs billed plus
  the $1 the owner approved for the Nov 22 refresh's fill. The cap bounds
  every fill run together (tallied from `x_archive/fill_requests.jsonl`), so
  at $32 this run could have spent up to $5.36.
- **Run:** after `x-counts` for Nov 1-22 (17 requests, $0.17), the estimate
  planned the 38 windows the Nov 22 collect had left empty (19) or short
  (19): ~$0.39 expected, ceiling $2.17. It read 94 posts in 66 requests
  ($0.47), stored 72 and set 22 aside; 35 windows ended done and 3 on
  their window budget, which a cleanup pass closed with no request. All
  fill runs: 5,422 posts, $27.11 of $27.64; `--estimate` plans none.
- **Why:** a cap at the approval makes the approval the bound, as the
  census caps do. It is raised only on the owner's say. The 106 posts of
  room left cover a fill about the size of Nov 22's (94 posts); a larger
  one needs it raised.
- **Rejected:** leaving $32, approved for the 2026-11-03 fill, as the bound
  for later ones.

## 2026-11-22: Optional window weights for the X series (raw stays the record)

- **Decision (the owner's call, 2026-11-22):** `phases --weights
  design|volume` (src/analysis/window_weights.py, `settings.PHASE_WEIGHTS`,
  "none" by default); raw, every post weighing 1, stays the definition of
  record, and the weighted CSVs and figures carry a `_<scheme>-weighted`
  suffix, so a weighted run never overwrites a file of record. On the
  x-archive fill's grid a sampled account's post in window w weighs
  N_w / h_w (volume) or min(cap_w, N_w) / h_w (design); take-all accounts,
  search rows and Trump's feed weigh 1. `visualize` and `export-web` take
  no weights.
- **Why:** a sampled account holds 5 posts a 35 h window on most of its
  grid but every post where an earlier pull read it whole, so raw counts
  its dense stretches many times over and a dense account over the rest
  of its tier (STATUS *Uneven density*: @marklevinshow 86% of pro-war
  MAGA's strike-phase war posts, @RealAlexJones 65% of anti-war MAGA's).
- **Choices the owner should know:**
  - h_w counts every post held in the window, with text or not (X's count
    counts them all). N_w is X's hour count: a bucket wholly inside counts
    whole; an edge bucket counts its posts held inside the window, plus
    its posts held nowhere in that hour (X's count less the held) pro-rated
    by overlap, so a held post at an edge counts only in the window that
    holds it. (Pro-rating whole edge buckets counted those posts in both
    windows: a lone read-whole @VP post weighed 2.09; fixed the same day.)
    N_w is never under h_w: X counts the posts there now, and one deleted
    since a pull read it is held but not counted (the 2026-11-02 probe found
    that counts/all takes in retweets and matches the cache).
  - A window with no cached count is weighted only where the weight needs
    none (a collect window whose manifest says `truncated: false`: N_w =
    h_w; under design, a window at its cap: cap_w / h_w). Any other post
    there has no weight and a weighted run that uses one is refused, naming
    the accounts and the `x-counts --estimate` to price: no weight 1, and
    no design weight under volume, which in a truncated window would be 1
    again, the undercount volume undoes. Until `x-counts` covers Nov 2 on,
    the six-phase `phases --weights` refuses: on the 2026-11-22 data, 492
    of the posts it uses under volume and 23 under design, all in phase 6.
  - The bootstrap keeps the account-day blocks and multiplies each day's
    resampling count into its weighted sums; the weights are held fixed,
    so the intervals carry no error in X's counts.
  - The weighted weekly lines keep a 3-week window only when its Kish
    effective number of war posts (sum w)^2 / sum w^2 reaches
    `WEB_MIN_WINDOW_POSTS` (15), not its post count: under volume one post
    can weigh 25-38, and 17 of the 115 five-phase tier-weeks with 15 posts
    are worth fewer (5 under design).
- **Rejected:** weighting take-all accounts too (read whole, their windows
  hold what X counts); normalising each account to equal weight (a
  different estimand: the tier as a panel of accounts); falling back to
  design weights under volume where the counts are missing (above).

## 2026-11-22: Phase 6, "midterms, standoff", from Nov 2 with a rolling end

- **Decision (the owner's call, 2026-11-22):** the analysis is no longer
  frozen at Nov 1. `config/timeline.py` gets a sixth phase, "midterms,
  standoff", from 2026-11-02 to `ANALYSIS_END`, and `ANALYSIS_END` rolls:
  at each pull it is the pull's last whole UTC day (2026-11-21 for the
  2026-11-22 pull). Phase 6 closes at the next regime change (major
  US/Israeli strikes resume or a deal is signed) or on 2027-01-02, before
  the new Congress sits, whichever comes first, the owner's call; its last
  day is then written into `PHASES`, and `ANALYSIS_END` stops rolling and
  stays at that day until the owner opens the next phase, which then rolls
  the same way (the last phase ends at `ANALYSIS_END`, tests/test_timeline.py;
  a pull in between adds no post to any phase). That last clause is a
  reading of the closing rule, not yet confirmed by the owner. Phases 1-5
  keep their dates (Feb 1 to Nov 1). The timeline gets the 33 curated events of Nov 1-21 (`selected` in
  docs/timeline_candidates_2026-11-01_to_2026-11-22.json: three on Nov 1,
  inside phase 5, and 30 from Nov 2), 171 events in all.
- **Why:** after the midterms there were neither major strikes nor a deal:
  limited "defensive" US strikes on Qeshm (Nov 2, Nov 17), Iranian drone
  and missile attacks on Bahrain, Iron Gate tightening the blockade, and on
  Nov 19 Trump deferring a strike decision to the new year. That is a
  stretch of its own, not the pre-election hold. A rolling end lets each
  refresh add to it without a new definition, and the rule that closes it
  is fixed now, before its data are read.
- **What changes:**
  - Phase 5's cells move slightly although its dates do not: the refresh
    adds posts inside it. Trump's feed ended Oct 31 19:28 UTC and now holds
    the rest of Oct 31 and Nov 1 (103 new posts, with text or not); X's
    previous pull ended Nov 1 23:12 UTC, and the 2026-11-22 collect adds
    its last 48 minutes (one post) along with phase 6. The point estimates
    of phases 1-4 stay put unless a post in them is rescored, but every
    interval moves a little: the block bootstrap resamples each account's
    days over all phases from one seeded stream, so phase-6 days change
    every replicate.
  - The whole war (`inference.WHOLE_WAR`: the heatmap's last column,
    `accounts.json`) runs Feb 1 to `ANALYSIS_END` and grows with it.
    `maga_weekly.json` and `trump_phases.json` (a sixth bar) run to it too;
    `events.json` gets "Midterms" (Nov 3, `settings.WEB_EVENTS`). The
    heatmap sizes to `len(PHASES)`.
  - `decomposition.json` stays strikes -> "midterm hold"
    (`settings.WEB_DECOMPOSITION_PHASE`) until the owner switches it. It
    took the last phase, which would have turned the post's contrast into
    one with a three-week phase without a word; export-web now refuses a
    setting that names no phase, or the first (the contrasts' base, which
    would export an empty chart).
  - `settings.LOYALTY_REFERENCE_DATE` stays 2026-11-01 (the first freeze's
    `ANALYSIS_END`), so the published loyalty tiers do not move. An account
    created after it counts as age 0, never a negative age, with a logged
    count. None behind the 98,668 collected replies was: the newest was
    created on Sep 25, so the published tiers are unchanged.
  - `event-study`'s broadcaster half takes every timeline event, so it
    gains the November events. It now reads only the posts from
    `ANALYSIS_START` to `ANALYSIS_END` (UTC dates), as `phases` does, so a
    pull's partial last day stays out, and marks `*` an event whose window
    runs past them (for the Nov 22 pull, the Nov 21 events: their post side
    is one day, not two).
  - The phase-6 reply posts, fixed before any reply is collected or read:
    "the two most-replied Trump posts dated in phase 6 (2026-11-02 to
    ANALYSIS_END) whose current stance-topic (Opus) label is iran_war,
    reply counts as of the 2026-11-22 feed pull". Read with the bound
    pinned at that pull, so it does not move with later pulls: dated
    2026-11-02 to 2026-11-21 by UTC date (`inference.assign_phase`;
    `ANALYSIS_END` at the 2026-11-22 pull), so the 12 feed posts dated
    Nov 22 are out. This reading is not yet confirmed by the owner.
- **Rejected:** staying frozen (the post-election stretch is the part of
  the war the midterms bear on); a closed Nov 2-22 phase (an end picked
  from the calendar, which the next pull would outgrow); a Nov 4 start
  that stretches phase 5 (it changes a closed phase's dates and so the
  published midterm-hold cells, and Nov 2 already holds the Qeshm strikes
  and Iran's two-day Hormuz offer); splitting at Nov 13 (two phases of
  about ten days, thin in war posts, cut where the news turned rather
  than at a regime change by the closing rule).

## 2026-11-22: The distilled scoring commands default to the scorer of record

- **Decision:** `score-distilled` and `score-posts` default to
  `stance_distilled_final_score_opus` into `score_opus_distilled`
  (`settings.DISTILLED_SCORER_DIR` / `DISTILLED_SCORER_COL`), and record
  the model dir and the sha256 of its config and weights behind each
  column they write in `<parquet>_columns.json` (the replies' record, and
  the one `teacher-check --source trump --merge` keeps beside the feed,
  which now travels with it in `sync-data.sh`). A column recorded as
  another model's or as a dir since refit in place, named for another in
  `settings.DISTILLED_COLUMN_MODELS` (the columns already in the data, by
  the dir their Job scores from), an LLM's (`score_<tag>` / `label_<tag>`)
  or holding scores no record names is refused, as is a dir with no model
  (checked before anything is recorded). The `score-distilled` Job names
  its old model and column, so it runs as before.
- **Why:** both defaulted to `stance_distilled`, the Haiku-taught holdout
  fit. A rerun with defaults after a refresh would have put its scores in
  the wrong column, or with only `--col`, added them to
  `score_opus_distilled`'s new rows: two models in one series. A dir name
  alone would not catch `stance_distilled`, which every `stance-distill`
  run rewrites in place (the 2026-09-30 hazard): hence the weights' hash.
  A column's first record takes the dir as it is then, so it cannot show
  that the history columns' scores came from today's `stance_distilled`.
- **Also:** a feed row that gains text now loses its labels with its
  scores (`label_opus` stayed while `score_opus` was cleared), as
  ts-fill-text clears them. The notes that said score-posts drops
  score_opus were wrong: it keeps it on every other row.

## 2026-11-02: The X holes are filled from search/all on collect's 35-hour grid; relabel gets caps

- **Decision:** `x-archive fill` (src/collectors/x_archive_fill.py) fills
  the X cache's holes from full-archive search: the late starts, the
  timeline-horizon holes (@WhiteHouse nearly every month, @LauraLoomer's
  February, March and June) and the collect windows that came back short
  (the 57 `FETCH SHORTFALL` windows among them). It is built and tested
  against a stub; the run is a paid run that waits for the user's approval
  of its estimate. relabel gets `RELABEL_MAX_CALLS` / `RELABEL_MAX_USD`,
  because the filled posts go through it.
- **Why search/all:** the timeline reaches back only ~3,200 posts and fails
  for @WhiteHouse, and the cursor has moved past the empty windows. The
  2026-11-02 probe found that search/all works on this app, returns
  retweets, and that counts/all counts them too. It bills $0.005 a post
  returned and nothing a request, so many small requests cost wall time,
  not money.
- **Why collect's grid and rule:** the filled stretches then follow the
  current design (2026-10-31): 35 h windows whose ends step through every
  clock hour and weekday, the newest 5 a window for a sampled account, every
  post for a take-all one. Each account's collect windows are reused as they
  are, and the grid steps back from the first one in 35 h steps to Feb 1,
  so every edge keeps its minute and second. A head under half a window
  merges into the first backward window, mirroring collect's tail rule.
  Nothing is added forward while the manifests end within half a window of
  the end of `ANALYSIS_END` (48 minutes today). A later collect run owns
  its whole span: an earlier run's windows inside it are dropped and the
  ones across its edges cut there, so a `collect --force` with longer
  windows replaces the incremental grid where it ran.
- **No forward windows (2026-11-22):** the grid used to add windows from
  the last collect window to the end of `ANALYSIS_END` once half a window
  or more was left there. With `ANALYSIS_END` moved past the last collect
  run, the fill would then buy posts newer than collect's cursor (the
  newest cached post) and move it, so the next collect would start past
  windows the fill had left short or not reached. The grid now ends at
  each account's last collect window (with none, at its newest cached post;
  nothing cached, no windows), and the plan logs per account what is left
  for collect: the forward pull stays collect's. Today's grid is
  unchanged (the manifests end 48 minutes before the end).
- **How it spends:** a window is picked when X's hour count, with the edge
  buckets counted whole, says it lacks a post. Its budget is that need plus
  9, so a window that still wants posts can always send one more request
  of search/all's 10-post minimum. Every fill run together stops at
  `X_ARCHIVE_FILL_MAX_USD`, tallied from a request log that records each
  request before it is sent (one answered but never logged counts at its
  `max_results`), and every request's `max_results` stays inside both
  limits. Held posts bound each request by
  id, so none is bought again. Requests carry ids only: X answers 400 to
  `start_time` with `since_id`, and to any mix of ids with `start_time` /
  `end_time` (the pilot, 2026-11-03), so a time edge goes as the id it maps
  to (an id carries its creation time in ms: every cached post's id falls
  inside its `created_at` second). A gap is skipped
  when every hour bucket it touches is held whole, checked when the walk
  reaches it rather than once before the first request. A sampled window's walk
  narrows each request with the hour counts and reads the crossing hour in
  15-minute slices; counts never end a walk early.
- **Estimate** (no call, 2026-11-02): 1,162 windows (259 late starts, 709
  empty, 194 short), 4,812 new posts, 5,070 reads ≈ $25.35 expected,
  6,111 ≈ $30.56 if posts bunch inside hours, ceiling $76.78;
  `--scope empty`: 968 windows, ≈ $24.29. The designer's scratch model put
  it at $25.60 / $24.33: it spread each edge bucket's count evenly, so it
  expected reads in edge buckets whose posts the cache already holds in the
  next window (about 46 reads, mostly the take-all accounts). The code
  tests each gap bucket by bucket, and narrows on what the window wants
  rather than on the expected count, which also needs fewer requests
  (2,671 against 2,779). The pilot (`--only WhiteHouse,PeteHegseth --since
  2026-08-01 --until 2026-08-08`: 8 windows, ≈ $0.18, ceiling $0.54) fits
  the shipped $1 cap. It checks that search/all serves @WhiteHouse, that
  the id bounds exclude held posts, and how billing counts.
- **Review fixes (2026-11-03, before any run):**
  - a request X answered but the run never logged (a kill, a power-off or
    a connection dropped mid-answer) was billed but missing from the
    tally, and the next run bought its range again. Each request now
    writes a pending line first;
  - with every gap's open flag fixed before the walk, a take-all window
    that found its last post could still try a gap whose bucket that post
    had closed, and stop on its budget. In a simulation of the full fill
    17-19 of 1,162 complete windows ended that way, marked truncated and
    planned again; none overspent;
  - after a `collect --force` (67 h windows for @WhiteHouse and
    @PeteHegseth, 77 h for @LauraLoomer), or an incremental run whose
    cursor sits before the earlier run's trailing empty windows, the old
    grid interleaved the two runs' windows into pieces as short as an hour,
    each with the full cap of 5: about 7.5 caps per 35 h against collect's
    5. Neither case is in today's manifest, so today's grid is unchanged;
  - an append after a line a kill cut was glued onto it, and both records
    were lost. `x_collector._append_jsonl` now ends the cut line first,
    which also covers collect.
- **Pilot (2026-11-03, $0.19):** `--only WhiteHouse,PeteHegseth --since
  2026-08-01 --until 2026-08-08`. The first two tries were refused with a
  400 before any post was read (the bounds above); with ids only, 8
  windows read 38 posts in 13 requests (36 expected), stored 36 and set 2
  aside; no held post came back. Windows over 30 days old answer with ids
  alone, search/all serves @WhiteHouse (whose timeline fails), and posts
  over 280 characters come back whole (the longest 513). One sampled
  window holding all X counts (4, under its cap of 5) ended "stopped:
  window budget reached": counts never end a walk, so a rerun asks its
  last gaps, free when they are empty. The user approved the full fill
  with the cap at $32.
- **Full fill (2026-11-03, $26.45):** every account, `--scope below`: 1,155
  windows (259 late starts, 703 empty, 193 short), planned at 4,776 new
  posts and ≈ $25.17 (≈ $30.36 if posts bunch inside hours). It read 5,290
  posts in 2,890 requests, stored 4,708 and set 582 aside; none came back
  already held. 1,046 windows ended done; 109 (55 take-all, 24 of @VP's)
  stopped on their window budget though X's hour counts showed them whole,
  and a rerun closed all 109 with no request ($0). With the pilot, 5,328
  posts ≈ $26.64 of the $32 cap; all 1,162 windows are done and
  `--estimate` plans none. Coverage (`x-counts --report`): the cache holds
  36.5% of X's Feb-Oct count (29.4% before); every account starts Feb 1-4;
  the take-all accounts hold 97-100% of X's count every month (a few a
  little over), the sampled ones 5 a window where they were thin
  (@WhiteHouse 10-44% a month, from 0-37%); no archive window is a `FETCH
  SHORTFALL`, and each of collect's 57 has an archive row. The new posts' labels went under caps raised within
  the user's approval of the fill: relabel 4,575 posts ($7.05, inside its
  6,000 / $12), Haiku topic labels on 4,671 ($0.78, under the new
  `TOPIC_LABEL_MAX_CALLS` / `_USD` 6,000 / $3), stance-topic on the 1,024
  new candidates ($2.00; `POST_STANCE_TOPIC_MAX_CALLS` 7,000 -> 7,600) and
  the census on the other 3,551 new X posts ($3.97 in two parts;
  `POST_CENSUS_MAX_CALLS` 17,000 -> 20,000, `POST_CENSUS_MAX_USD` $28 ->
  $33). Every output now includes them; the pre-fill posts alone still give
  the old tier table cell for cell.
- **relabel caps:** each submit and resubmit is checked against the
  estimate's ceiling, before any client is built: input from the llm_prompt
  usage fit, output at its p95 (113 tokens), batch prices, no cache.
  6,000 calls and $12 cover the fill's ~4,700 posts with text (≈ $7.6
  expected, ≈ $9.1 ceiling) with ~25% room. A larger set goes in `--limit`
  parts, each one passing the caps.
- **Rejected:**
  - one request over the whole window: it re-buys held posts and reads
    whole windows for 5 posts (≈ $49);
  - storing a page's extra posts in the cache: a sampled window would hold
    more than collect ever keeps. They go to a side file and are used
    first if a later walk wants them;
  - gating each run on the ceiling, which is 3x the expected spend: the
    run maximum is min(ceiling, the cap left);
  - the probe's 1.1 s pacing: search/all allows 300 requests per 15
    minutes, so a request every 3.1 s;
  - re-ranking windows that still hold posts from the old 14-day slices:
    the fill only adds the newest posts a window lacks, and never thins a
    window it paid for;
  - a `--count-slack` option for undercounted windows, which waits for the
    pilot.
- **Open (the user's call):** after the fill a sampled account is dense
  where Feb-Apr was read take-all and at 5 per window elsewhere: `phases`
  weights every post equally (the filled posts were folded into every
  output on 2026-11-03).

## 2026-11-02: Definitions of record after the Claude credit jobs

- **Decision (the user's calls, 2026-11-02, after the findings check on the
  seven collected label jobs):**
  1. **The war-post flag of record is Opus's topic class**
     (`settings.TOPIC_SOURCE = "opus"`): a post is a war post when its
     current `post-label` stance-topic label (claude-opus-5,
     post-stance-topic-2026-11-02) says `iran_war`, whichever set labelled
     it: the war candidates, the 1,500-post random arm (which now joins every
     series: same prompt, model and text check) or the census. A post with no
     label made from its text now counts by the old either flag, with a
     warning that counts them; no label file at all is an error, not a
     fallback. Every `inference.war_flag` reader takes it: `phases`,
     `visualize`, `export-web` (weekly series, accounts, the shift-share
     decomposition, Trump's phases), the Trump check's report and the
     `x-backfill-text` war counts; `--topic either|llm|keyword` stay for
     comparison. `summary` and `event-study`'s broadcaster windows read no
     topic flag (all-post means) and are unchanged. The stance of record on
     X stays score_opus.
  2. **A census labels every other post** so the flag rests on an Opus
     label everywhere: `post-label estimate|submit|status|collect --job
     stance-topic-census` sends stance-topic's prompt and model, into its
     label file and columns, to every post with text (X accounts, search
     rows out, and Trump's feed) without a current stance-topic label. It
     has its own batches and caps (`POST_CENSUS_MAX_CALLS` 17,000,
     `POST_CENSUS_MAX_USD` $28); its output is measured by stance-topic's
     50-call pilot and 6,375-call batch pooled (67.6 tokens a call, p95 90,
     input x 0.941), so it takes no pilot. Approved at about $22 of credit.
     The no-call estimate: 16,047 calls (13,271 X, 2,776 Trump), $24.53
     expected at batch prices with 89% cache reads (~$21.7 at the
     stance-topic batch's own rate, which read the cache on every request;
     ~$34 at the no-handle batch's ~59%), ceiling $56.95 with no cache hits.
     The dollar cap gates a submit on billed spend so far plus that
     submit's ceiling, so a cap at the ceiling ($60) would pass one submit
     of the whole census at any cache rate. It is held at $28 instead, ~25%
     over the approval, and the census goes in `--limit` parts collected
     between them: a run that bills high is refused before it passes the
     approval, and goes back to the user. Jobs that share a label file refuse to send while the
     other's batch is open.
  3. **Trump's stance of record is score_opus**
     (`settings.TRUMP_STANCE_SCORE_COL`): Opus 5 on llm_prompt, the X tiers'
     model and prompt, from `teacher-check --source trump --merge` (3,221 of
     his 3,222 posts with text). `phases --source trump` and export-web's
     trump_phases default to it; a post without it is left out with a
     count, never imputed. score_opus_distilled stays available (`--score`).
  4. **The reply figures are the pooled draws:** the first and fresh random
     draws together (1,071 + 8,000 = 9,071 labelled), as
     `REPLY_POPULATION_FRESH_DRAWS` already had it. export-web logs the
     basis and puts each post's labelled draws (`labelled`,
     `labelled_fresh`) in replies.json; it warns only when it exports
     without the fresh draws.
  5. **The praise rule stays:** v2 (praise for a deal, ceasefire or pause
     counts against the war) is the reply label set of record; v2b, the same
     prompt without the rule, is reported beside it (`reply-label report
     --job v2b`, `reply-population --labels v2b --first-draws`).
  6. **The loyalty gradient is a command:** `reply-loyalty` (free;
     inference.reply_loyalty) gives the Opus stance of low-, medium- and
     high-loyalty repliers and high minus low per tracked post, over every
     post pooled, and within posts (each post's gap averaged by post size),
     on the v2 pooled draws, design-weighted with reply-population's strata,
     resampling and finite-population correction. A replier's tier takes the
     account's age on `settings.LOYALTY_REFERENCE_DATE` (2026-11-01,
     ANALYSIS_END), not the run date, so tiers no longer drift;
     event-study's segment_by_loyalty keeps the run date. On the 2026-11-02
     data: 60,852 repliers (27,827 low, 29,768 medium, 3,330 high; a tier
     is per reply, from that reply's account snapshot, so the 73 repliers
     whose bio or account differs between replies count in two tiers and
     the tiers add to 60,925), high minus low +0.145 [+0.10, +0.20] pooled,
     +0.125 [+0.07, +0.18] within posts, reversed on the deal post (-0.14).
- **Why:** the either flag took in ~1,300 X posts Opus classes off the Iran
  war (keyword-only candidates are about a third Iran-war) and missed about
  29% [26%, 32%] of the Iran-war X posts (134 of the 1,500 random unflagged
  posts); Opus gives off-topic posts a stance from the author, so both errors
  move tier means. Trump's whole feed now has Opus labels from the X tiers'
  model and prompt, and with the analysis frozen the distilled model saves
  nothing; it also reads the collapse phase 0.07 [0.02, 0.12] too low. The
  fresh draws are a random sample of the same design as the first ones,
  and pooled they narrow the reply intervals (the loyalty gap's from
  [-0.06, +0.22] on the first draws to [+0.10, +0.20]).
- **Headline move, X by tier (data copy, before the census):** the
  administration's strike-to-midterm war-post change goes from -0.200
  [-0.30, -0.10] (either) to -0.131 [-0.27, -0.00] (opus), and pro-war MAGA
  minus the administration in the midterm hold from +0.146 [+0.01, +0.27]
  to +0.204 [+0.02, +0.39].
- **Rejected:** keeping the either flag (its errors are measured now, and
  they fall on the late phases where war posts are few); the Opus flag on
  the candidates only, with the random arm kept out (it leaves the ~29%
  missed posts out of every series; the census closes that); score_opus_distilled
  for Trump (a second scorer in the published series, and biased by phase);
  the first draws only for the replies (the fresh draws are the same
  design, 7.5 times as many); dropping the praise rule (a reply that cheers
  a deal does oppose escalation; v2b shows how much the rule moves).

## 2026-11-02: One alternate post-rater path; Trump's whole feed on score_opus; unjudgeable topic posts

- **Decision:** labels on broadcaster posts beyond score_opus go through one
  path, `post-label estimate|pilot|submit|status|collect|report --job <job>`
  (src/analysis/post_labels.py), whose parameters are the model, the prompt
  version and the post set, on the batch transport the teacher checks use.
  Each job has its own label file, state file, caps and report, and its
  columns carry the model's tag; none is ever merged into score_opus or
  sentiment_all.parquet. `phases --score <col>` joins a job's column from
  its label file onto the frame's war candidates (keyword OR Haiku) when the
  post's text is the one labelled, and `phases --topic opus` counts a
  candidate as a war post when its stance-topic label says `iran_war`.
  - `stance-topic` (claude-opus-5): a new prompt that classes the post
    (iran_war / war_or_peace_general / other_conflict / not_war) and scores
    the author's position on U.S. military action against Iran, null off
    the Iran war, with the handle where llm_prompt has it (just before the
    post). The topic definitions are topic_prompt's, the scale and "position,
    not tone" v2's; it adds that a repost counts as the author's post. The
    instructions come first, ~710 tokens, so they go as a cached prefix
    (Opus 5's minimum is 512). Columns `score_opus_stance`, `topic_opus`. Set:
    the 4,925 war candidates (X accounts 4,479, Trump 446) plus 1,500 X posts
    no filter flags (the smallest seeded hashes of their ids, frozen by the
    first pilot or submit), which only measure what the filters miss.
  - `rater` (claude-opus-5-5, effort low): llm_prompt, the score_opus prompt
    byte for byte, on the 4,925 candidates. Column `score_opus55`; the job
    refuses claude-opus-5 and Haiku (their `score_<tag>` are existing
    series). Its reply arm is `reply-label --job v2-rater`: the v2 prompt
    unchanged on the 1,157 v2 replies, in its own file, set against the v2
    labels by its report.
  - `stance-topic-nohandle`: stance-topic without the sentence naming the
    author, on a seeded paired subsample of the X candidates: all 272
    religious and 86 opposition posts, 400 each of admin, pro-war MAGA,
    anti-war MAGA and media (1,958). Its report pairs it with stance-topic's
    labels by tier; its columns are no series.
  - Reports (aggregates only): Pearson, Spearman, MAE, sign flips and
    Bland-Altman (mean and SD of new - score_opus, 95% limits) by tier and
    phase; the topic class against which filter flagged each candidate; the
    random arm's Iran-war share with a Wilson interval and what it implies
    for the unflagged pool; the no-handle shift by tier with its interval.
- **Trump's whole feed:** `TRUMP_TEACHER_CHECK_MAX_CALLS` raised from 500 to
  3,300 so `teacher-check --source trump --all` can label every post with
  text (3,222; the 400 labelled already are reused, 2,822 to do).
  `--merge` writes score_opus / label_opus onto the feed parquet by id
  (score_opus_distilled stays), claimed in the feed's own column record;
  `phases --source trump --score score_opus` then works. The Trump default
  in `phases` stays score_opus_distilled: switching it is the user's call.
  Not merged yet: score-posts may still be writing that parquet.
- **Pilots and caps:** `post-label pilot` (direct, 50 calls by default)
  sends the batch's own request and records the billed input (with cache
  writes and reads) and output tokens and each answer's stop reason; the
  estimate is then calibrated on it (input scale, output mean, p95 for the
  ceiling, whether the cache engaged). Only a pilot of the job's current
  prompt version, max_tokens and effort counts. Without one, batches of a
  model and prompt send at most `POST_PILOT_MAX_CALLS` (100) calls in all,
  except llm_prompt on claude-opus-5, whose output the usage fit measures;
  and once such a pilot has a max_tokens stop no batch goes, `--limit` or
  not (Opus 5.5 always thinks, and thinking counts against max_tokens).
  Each job's caps bound its whole run: every pilot (direct prices) and
  batch (billed, or its ceiling until collected), on any model, plus the
  next batch's no-call ceiling (no cache hits, output at the pilot's p95,
  twice the guess before a pilot). Batch collects now record output tokens
  a call (mean and p95) and stop reasons for every check.
- **Estimates (no call, 2026-11-02, batch prices):** Trump's feed $5.10 on
  the check batches' usage fit (0.3628 tokens a character + 35, 77 output;
  ceiling $6.06), against the old characters / 2 figure of $5.99.
  stance-topic $13.82 (6,425 calls, output guessed at 110, 89% cache reads;
  pre-pilot ceiling $34.39 over the $30 cap until a pilot replaces the
  guess), rater on Opus 5.5 $10.75 (4,925 calls, output guessed at twice
  Opus 5's 84; ceiling $18.96, cap $20), no-handle $4.17 (1,958 calls;
  ceiling $10.44 before a pilot, cap $9.50), the reply arm $1.69 (ceiling
  $3.14 at twice Opus 5's 67.8 output tokens while unmeasured, cap $4).
  Each 50-call pilot is about $0.21-0.23 direct (ceilings $0.39-0.54); the
  reply arm's 50-call batch pilot $0.07. The caps hold the run's ceiling up to a pilot p95 of
  ~160 output tokens on the stance-topic jobs and ~350 on the rater.
- **Topic-label failures:** each answer Haiku gives with no verdict (a
  link share: it starts explaining it can't open the link and runs out of
  its 32 tokens) is recorded in `topic_unjudgeable.parquet` with its batch
  and the length of the text it was sent (a submit records each length), and
  a post with three such answers on the same text
  (`TOPIC_UNJUDGEABLE_MIN_ATTEMPTS`) is not sent again
  (`--retry-unjudgeable` overrides; `topic-label unjudgeable
  --results-file` records a past batch's for free). It keeps no Haiku
  label, so `war_flag` counts it by the keyword pattern as before; errored
  or expired requests are retried, not recorded.
- **Review fixes (same day, before any spend):**
  - The post caps bounded each batch, so `submit --limit` batches (which
    the refusal message suggested) could together pass a dollar cap, and
    repeated `--limit 100` batches could skip the pilot: the caps now bound
    the run as v2-fresh's do (pilots included), the unmeasured gate counts
    the batches already sent, and no message offers `--limit` as a way
    round a cap. The same holds for the reply arm (`v2-rater`).
  - A max_tokens stop in the pilot now refuses every batch (`--limit`
    used to switch the check off), and a pilot of another prompt version or
    effort no longer counts as a measurement.
  - The reply ceiling priced output at the mean even unmeasured: it is twice
    Opus 5's length until measured, and a pilot-measured model is recorded
    with its p95 (`{"mean", "p95"}`), which the ceiling takes; Opus 5's
    1,141-call mean stays as both (over thousands of calls the mean bounds
    the total). v2-fresh without `--post` is only a pilot-sized `--limit`.
    A reply submit refuses once a batch of the job on that model had an
    answer cut at max_tokens (`REPLY_LABEL_MAX_TOKENS`).
  - Unjudgeable after one no-verdict was too soon: in the four topic batches
    to 2026-11-02, 30% of the posts got a verdict on the next try after one
    no-verdict, 25% after two, 20% after three or more (389 posts are
    unlabelled with a no-verdict: 214 with one, 102 with two, 73 with three
    or more). A resend costs ~$0.0001, so a post waits for three, counted
    per batch or file on the same text, and an answer is put down to the
    text the submit sent, never one changed since.
  - A label made from an older text counted as done, so the post was never
    labelled again while every reader dropped the label: it is now to do,
    and the new label replaces it (the old one to `*_superseded`); the
    text-change paths (x-backfill-text, `collect --force`, ts-fill-text)
    now move the post-label caches' labels aside as they do relabel's.
  - `column_owner` claimed score_opus for the rater on claude-opus-5 (a
    pair the job refuses), which sent the reader of a missing score_opus to
    a refused command: refused pairs own no column. `phases` on a
    post-label column (war candidates only) printed all-post, share and
    share-effect figures that were really candidate figures: they are NaN
    and only the war-post columns print.
  - The no-handle report's ALL row pooled a subsample that takes two tiers
    whole and 400 of each larger one: it now weights each tier's pairs by
    its pool over its pairs (the interval: see the second look below).
  - score-posts does keep score_opus (the doc said it drops it), but it
    reads the feed when it starts and writes it back whole when it ends, so
    a `--merge` meanwhile would be lost: it now writes the file atomically
    with a `<feed>.scoring` marker, and the merge refuses while the marker
    names a live process (on dkbl1: the GPU Job's run is on dkbl2, so a
    merge goes after its `sync-data.sh pull`, AGENTS.md).
- **Second look at the fixes (same day, before any spend):**
  - Every batch create (the checks, post-label, reply-label, relabel,
    topic-label) is sent once: the SDK retried a timed-out or dropped
    create with no idempotency key, so a batch the server had made would be
    made again and only the second recorded (billed outside the run caps,
    and a reply batch never deleted). A failure without an answer keeps a
    "submitting" state (relabel and topic-label now write one too) that
    every submit refuses on; a 4xx or 529 answer, which comes before any
    batch exists, puts the last state back.
  - relabel refuses any model but claude-opus-5 (the path rejected below
    still ran end to end, uncapped, at Opus 5's output length).
  - A pilot counts as the measurement only with `POST_PILOT_MIN_BILLED`
    (40) billed answers pooled: a `--n 1` pilot set the ceiling the dollar
    cap is checked against at one answer's length and opened the unmeasured
    gate. A smaller one is shown but stays a guess; its max_tokens stops
    still refuse.
  - A max_tokens stop in a collected post-label batch of the current
    request refuses the next submit, as the reply path already did (cut
    answers are not kept, so they would go again and be cut again).
  - A pilot is on record before its first call (in_progress, at its direct
    ceiling) and saves its labels and usage every `POST_PILOT_SAVE_EVERY`
    answers: a pilot killed outright (dkbl1 powers off) lost both, so its
    posts were paid again and its spend left the caps.
  - The collect of a reply batch syncs the disk before the delete, which
    cannot be undone (a new label file or results archive could still be
    in memory when the results left the API). The unjudgeable record, the
    column records and the relabel and topic-label caches are written
    temp-then-rename.
  - The no-handle ALL interval is the linearized one of its weighted ratio
    (e = 1{both iran_war} (shift - the weighted shift), stratified by
    tier), which counts that the posts both arms call iran_war are a random
    subset: the earlier "stratified" formula left that term out. Each
    tier's pairs are a sample of that tier's, with no finite-population
    correction, as in the per-tier rows (Opus's answers are draws too).
  - `phases --score score_opus_stance` says that its war posts are the
    `--topic` flag AND Opus's iran_war class (the score is null off it)
    and names the like-for-like baseline, `phases --score score_opus
    --topic opus`; export-web warns when replies.json pools the fresh
    draws, since the published prose cites the 1,071-draw figures.
- **Why:** every published stance rests on one model and one prompt that
  asks for "sentiment" and names the author; the Pope's -0.77 and the
  administration's keyword-only war posts rest on the loose filter; Trump's
  feed is the one published stance series not on score_opus. Each paid run
  still gets its own estimate and the user's go.
- **Rejected:** `relabel --model claude-opus-5-5` (no cap, a model-blind
  estimate, and before the tag fix it merged into score_opus); writing the
  new columns into sentiment_all.parquet (`analyze` rewrites it, and a read-
  time join cannot put a random-arm label into a series); Fable 5.1 as the
  second rater (the user chose Opus 5.5); the no-handle arm on all
  candidates (paired differences have little variance, so ~1,900 measure a
  tier's shift to about +-0.02); a prompt for stance-topic with the post
  first (its instructions could not be cached).

## 2026-11-02: One reply-label path; per-model prices and tags; batches deleted after collect

- **Decision:** further Opus reply labels go through one path, `reply-label
  estimate|submit|status|collect|report --job <job>`, whose parameters are
  the prompt version, the model and the id source, on the v2 run's prompt
  code, id-keyed label cache and batch transport. Three jobs, each with its
  own label file, state file, cap and report, none writing the v1 or v2
  files:
  - `v2b`: the v2 prompt less the one sentence that makes praise of a
    strike a position for the war and praise of a ceasefire, a deal or a
    hold-off one against (both halves, so the test stays symmetric), on the
    1,157 stance-sample replies with text. `reply-population --labels v2b`
    weights it.
  - `cat-v2`: the six categories of `event_study.STANCE_PROMPT`, word for
    word, asked v2's way (the parent post as the cached prefix, the whole
    reply, no author handle), on the same 1,157 replies. The Haiku
    categories stay as history. Their population shares weight the first
    random draws only (not the flipper cohort), as `reply-population` does.
  - `v2-fresh`: the v2 prompt unchanged on a second random sample,
    `reply-fresh-sample`: 1,000 replies with text per tracked post, split
    across the valence buckets in proportion to the post's replies, drawn
    within a bucket from those not already first draws, as the smallest
    seeded hashes of their ids, and recorded in its own manifest before any
    is sent. Same scorer as the v2 labels, so `reply-population` pools both
    files as the v2 label set, in its direct and its model-assisted columns
    (`REPLY_POPULATION_FRESH_DRAWS`; off reproduces the 1,071-draw figures,
    and which estimand is published stays the user's call); within a post
    and bucket the first and fresh draws together are one simple random
    sample, so the bucket weighting is unchanged. A drawn reply that already
    carries a v2 label keeps it. Sent one post per batch (`--post`,
    enforced; `--limit` for a pilot), under `REPLY_FRESH_MAX_CALLS` (8,500)
    and `REPLY_FRESH_MAX_USD` ($21.50), which bound the whole run: a submit
    counts the calls its earlier batches sent and the spend they were
    billed, and the draw refuses more than 1,000 a post or a manifest whose
    run would pass either cap.
- **Estimates:** calibrated on what the 2026-10-05 v2 batch was billed
  (1,141 requests): each post's prefix tokens, 0.350 tokens per reply
  character, 67.8 output tokens, a cache read on 89% of a post's requests
  where its cached block reaches the model's minimum (512 on Opus 5),
  another prompt's prefix moved by its extra instruction characters at 2.67
  a token. The ceiling has no cache hits: every request on a post whose
  block reaches the minimum writes it (1.25x), and only those requests
  carry a cache breakpoint, so the others can't pay a write the estimate
  leaves out. At Batch prices on claude-opus-5: v2b $2.11 (ceiling $2.66),
  cat-v2 $2.32 ($4.30, output at twice its 83-token guess while
  unmeasured), v2-fresh $14.90
  ($20.21) for 7,995 calls (5 drawn replies were labelled already); per
  post $1.32-2.29 (ceilings $2.02-3.40).
- **Shared fixes:** a per-model price table (`settings.MODEL_PRICES`: input,
  output, cache write and read multipliers, batch discount, cache minimum)
  prices every estimate and spend tally; a model with no row is refused.
  Column tags no longer collide (`claude-opus-5-5` was tagged `opus`, so a
  `relabel merge` of it would have replaced score_opus): Opus 5.5 is
  `opus55`, Fable 5.1 `fable51`, and `relabel merge` refuses a column
  `sentiment_all_columns.json` records as another model's. A collect whose
  results stream breaks downloads `results_url` itself, and a collect of a
  batch that carried replies deletes it on the API (`--keep-batch` to keep
  it), so private replies are not kept there for the 29 days results
  otherwise stay.
- **Why:** the June deal's anti-war reading rests on an instruction the
  prompt states outright; the Haiku categories never saw the parent post and
  named the author; the published reply intervals rest on 1,071 labelled
  draws. Each paid run still gets its own estimate and the user's go.
- **Review fixes (same day, before any spend):** the fresh caps were per
  batch, so eight per-post submits could each pass them, and `--n` had no
  bound: both now bound the run (above). The ceiling priced the cached
  block at 1x, under the 1.25x a missed cache costs: corrected, which put
  the run's ceiling over the first $20 cap, now $21.50 (the same ~6% slack
  as the call cap). A model whose output length is unmeasured (Opus 5.5:
  thinking may run longer) sends at most a 50-call pilot under a dollar cap
  until its figure is in `REPLY_OUTPUT_TOKENS`. A failed, pending or kept
  delete is retried by the next submit before it archives the state (it
  refuses while the delete fails); a 404 counts as deleted. The results
  download asks for `accept-encoding: identity` and never resumes an
  encoded body, so a Range offset always counts the bytes held.
  `reply-population` pools a post's fresh draws only once 98% of them are
  labelled (before its batch, only reused flipper labels sit there), and
  label sets are compared on the same draws: `--first-draws`, and the v2b
  report's paired v2 - v2b population difference
  (`inference.reply_population_paired`). The bootstrap gained the
  finite-population correction (the fresh draws sample up to a third of a
  bucket; the first draws sample 0.4-8% of theirs, so their intervals
  narrow by at most ~4%, mostly under 1%). The fresh report
  dropped its unweighted ALL row. cat-v2 keeps the six definitions word for
  word; "opposes THIS action" can read as opposing the de-escalation on the
  ceasefire posts, so its report counts, on those posts, the categories
  filed anti-war that v2 scored pro, to read on a 50-call pilot first.
- **Rejected:** writing the fresh labels into the v2 file (it would change
  the 1,157-reply v2 report and couple two batch checks to one parquet);
  excluding every labelled reply from the fresh frame (the flipper cohort
  could then never be drawn, a small bias the clean design avoids);
  `relabel --model` for a second rater (it has no cap and, before this,
  merged into score_opus); a direct-API path for the new jobs (Batch only,
  `--limit` for a pilot).

## 2026-11-01: X's own counts before any full-archive fill

- **Decision:** before any archive fill is bought for the X holes, fetch
  X's own post counts (`x-counts`: counts/all, $0.010 a request, 31 days a
  request at any granularity, so about $1.53 for every account over
  Feb-Nov in hour buckets) and run a tiny full-archive probe (`x-archive
  probe`, at most $0.12).
- **Why:** the 2026-11-01 collect logged ~22 windows that returned 0 posts
  next to dense truncated ones ("possible fetch failure"), and @WhiteHouse
  kept 25 posts in 31 windows (281 cached for April, 15 since Oct 1). The
  timeline can't say whether those windows were silent or failed, and the
  cursor has moved past them. Per-hour counts can, window by window
  (`x-counts --report`), and the monthly table shows the late starts and
  the May-Jul holes. Counts are billed per request, not per post.
- **What the probe decides:** search/all is the only way back past the
  ~3,200-post timeline horizon, but one docs page still calls the archive
  endpoints Enterprise-only (a forum report shows a 403
  client-not-enrolled), and the search index may drop native retweets from
  from: queries, which we count as messaging (2026-10-04). The probe asks
  for two whole UTC days of @PeteHegseth the cache holds whole (February,
  take-all; the uncapped Sep 13 slice), retweets and originals both, one
  page each, compares id for id, and counts his posts per day with and
  without `is:retweet`. `no archive access` ends the archive idea;
  `retweets dropped` makes a fill originals-only, which changes what an
  account's messaging means; `archive works incl. retweets` lets a fill be
  planned at $0.005 a post; `misses older posts` limits it to recent
  months. The `is:retweet` count also says whether the report's verdicts
  compare like with like.
- **Design:** only a 403 is a result (saved for the probe); a 401 (bad
  token) or a usage-capped 429 stops the run unfinished, and no further
  request is made either way; any other 429 waits a bounded number of
  times. A stretch X answers short of its documented 31-day paging is
  recorded only as far as its buckets reach, so the cache never holds
  false zeros. The counts cache key ignores the case of `from:` handles.
  Both caches sit outside the `data/raw/x/*.jsonl` glob; both commands
  take the collect lock, and their estimates make no call.
- **Rejected:** buying a fill on the strength of the docs, which contradict
  each other on access and say nothing reliable on retweets;
  `counts/recent` (7 days only); minute buckets (same price, 60 times the
  rows; the report gives a `lo-hi` range where hour buckets cut a window's
  edges).

## 2026-10-31: X gaps are walked in 35-hour windows; heavy accounts are sampled per window

- **Decision:** `collect` walks each account's gap oldest first, from its
  cursor, in fixed 35-hour windows (`GAP_FILL_WINDOW_HOURS`). The 11
  accounts in `ACCOUNT_WINDOW_CAPS` keep the newest <= 5 posts of every
  window, with no rollover: 48 per 14 days, the May-Sep density. Every
  other account is take-all: it reads every post, window after window, up
  to its backstop (`ACCOUNT_CAP_OVERRIDES` / `MAX_TWEETS_PER_USER`), and
  defers the windows it can't afford to the next run. No request asks for
  fewer than 5 posts (X's minimum, billed anyway); a window stops after 20
  pages; in an incremental run or a first pull each window's posts are
  appended as soon as it is read (a `--force` merge is written at the end,
  or with what it read when it fails); each window gets a row in
  `data/raw/x_sampling/` once its posts are stored; the plan maximum counts
  the $0.010 user lookup per account and is strict (a search stops once
  fewer than its 10-post minimum are left); `collect --only` narrows a run.
- **Why:** the 14-day split (2026-09-16) gave every slice an equal share of
  the cap, and the endpoint is newest-first, so a heavy account's capped
  slice kept only the newest ~0.9-1.6 days of each fortnight. The slices
  ended on the same weekday and hour, so those blocks were 72-78% Saturday
  and Sunday posts, and alternate weeks were empty. A 35-hour window
  (35 = 11 mod 24, coprime with 24) moves its end 11 hours later on the
  clock, and a day and 11 hours later in the week, each time: every 24 windows (exactly 5 weeks) end once at every clock hour
  and 3-4 times on every weekday. Whole-day lengths lock the weekday and
  hour; 36 h only alternates two hours. A per-window cap fixes the density
  at about 48 per 14 days over a gap of two weeks or more (within ~5%):
  a run's last window still gets 5 when it is only 17.5-35 h long, so a
  gap under 35 h is one window of 5, up to twice as dense, and sampled
  accounts should not be rerun within a few days. The planner lengthens
  the windows (to the next length coprime with 24) only when the caps
  would exceed the backstop. For a run at ~14:00 UTC on Nov 1 the plan is
  31 windows and at most 155 posts per sampled account (about 48.8 per 14
  days): 4,705 reads + 17 lookups, about $23.70. (At 00:00 UTC it is 30
  windows, 151 per sampled account, 4,661 reads, about $23.47.)
- **Forced runs on sampled accounts:** a forced plan covers Feb 1 to now
  at one density, so with a 450 backstop its windows grow to ~73 h. On a
  cache that stops half a window or more before now, that would sample
  the uncached tail at about half the incremental density and then move
  the cursor past it for good, so the planner skips the account until an
  incremental run has caught it up.
- **Window edges:** X's docs do not settle whether `end_time` is
  inclusive, so windows share their edge second (`[s, e]` then `[e, ...]`)
  and posts are deduped by id before they are stored. No second can be
  missed either way; at worst a post exactly on an edge second is bought
  twice. The take-all backstop counts every post returned, duplicates
  too, so the maximum stays strict.
- **Caveat:** phase-4 contrasts for the sampled accounts mix this design
  change with real change (their May-Sep blocks were weekend-heavy at fixed
  hours); check them against the take-all accounts before publishing.
- **Rejected:**
  - Rollover for sampled accounts (a quiet window's unused cap passed on).
    In both design-review replays it would give the mid-rate accounts
    (@POTUS, @StateDept, @RealCandaceO, @PeteHegseth, @VaticanNews) 7-15%
    more posts at the same war share and stance bias (within ~0.01), but it
    makes later windows denser (tilt ~1.0-1.3x), moves the share lost past
    the ~3,200-post horizon into later windows, and makes the inclusion
    rule depend on the run. min(n_w, 5) per window is a plain stratified
    sample, and the per-window manifest supports volume weights later.
  - 41-hour windows with rollover: the tail left unread, uneven weekdays,
    caps resized per run.
  - G/n slices with rolling shares: the length can land on 36 h.
  - Allocating reads by volume from the counts endpoint: paid; maybe later.
  - Repairing a torn last cache line after a crash: deferred. Appends now
    flush and fsync.

## 2026-10-07: The parent-post reply scorer stays an experiment

- **Decision:** `score_opus_distilled` stays the reply scorer of record. The
  reply scorer that reads each reply with its Trump post (`reply-distill`,
  variant `ctx`) is not cross-fitted or published.
- **Why:** leave-one-post-out against the v2 labels it beats the scorer of
  record where context decides stance (June deal 0.14 -> 0.62 Pearson,
  ceasefire 0.32 -> 0.70, hold-off 0.54 -> 0.76; pooled 0.58 -> 0.64,
  seeds 0.63-0.65) and loses some on the hawkish posts (power plant 0.72
  -> 0.58, strikes 0.77 -> 0.70). The published shares are unbiased either
  way; a better scorer only narrows `reply-population`'s intervals. On the
  same held-out predictions the mean intervals would narrow for three
  posts (deal about -35%, ceasefire -28%, hold-off -17%) and widen for
  three (+8% to +20%), and the pro / anti share intervals barely move.
  Not worth a published scorer whose per-post fits aren't kept.
- **Rejected:** cross-fitting and publishing `score_ctx_crossfit`;
  picking the scorer per post by which one did better (chosen on the
  same labels it would be judged by).

## 2026-10-06: A reply-trained scorer feeds `reply-population` only cross-fit

- **Decision:** the reply-domain scorer (`reply-distill`: the posts-only
  model fine-tuned on the v2 reply labels, the reply alone or with its
  parent post) is judged leave-one-post-out against the published scores,
  and reaches `reply-population` only as a cross-fit column: each post's
  replies are scored by a fit on the other seven posts' labels
  (`--crossfit`, `score_<variant>_crossfit`). `reply-population` refuses a
  column from a fit on all the labelled replies (`--fit-all`,
  `score-replies-ctx`); `reply_sentiment_columns.json` records which model
  wrote each such column.
- **Why:** the model-assisted estimate is the model's census plus the
  labelled sample's mean of Opus minus model. A model fit on that sample
  nearly reproduces its labels there, so the correction and its interval
  shrink while the model's error on the other replies goes uncorrected. A
  per-post cross-fit keeps census and correction from one model the
  post's sample is new to, so the estimate stays unbiased and a better
  scorer narrows the interval honestly.
- **Rejected:** weighting the full-sample fit's column; the full-sample
  fit for the census with out-of-fold predictions for the correction
  (mixes two models: biased by their difference).

## 2026-10-06: Truth Social quote posts count as messaging; the textless Trump posts were never ReTruths

- **Decision:** a Truth Social quote post counts as the account's messaging,
  like a ReTruth. One with no words of its own carries the quoted post's
  text, stored as `RT @acct: <quoted text>` with `quote_of`; one with words
  of its own keeps them as sent (after Truth Social's `RT: <link>`
  fallback) and gains `quote_of`. A bare `RT: <link>` has no text
  (`src/text_rules.py`). The collector does this for new pulls;
  `ts-fill-text` re-read by id the cached posts with no words of their own
  (free, anonymous) and rewrote them the same way.
- **Why:** quoting a post without comment is the same amplification as a
  ReTruth (2026-10-04, retweets and ReTruths). Until now the collector
  ignored `quote`, so a quote with no words was stored empty or as the bare
  fallback, which counted as text and was scored on a URL.
- **Correction:** the notes took the 1,622 textless Trump posts for
  ReTruths whose text the collector dropped, plus images and videos, and
  the 2026-10-04 retweet entry says the collector had stored ReTruths
  empty. None was a ReTruth: the cache already held 185 ReTruths with
  their text. Read again by id (1,820 reads: the 1,622 and 198 stored as
  only the fallback), they are 1,589 media-only posts (image or video, no
  caption) and 231 quote posts, all quoting an earlier post of Trump's
  own; only 10 of those quoted posts have text. Those 10 now carry it, so
  those words count twice, as they would in a ReTruth of his own post; the
  other 188 fallbacks have no text. His feed has 2,550 posts with text of
  4,360 (was 2,738) and 1,810 without (1,589 media-only, 221 quotes of his
  own posts with no text). What was made from the old text is in
  `*_superseded.parquet` (198 feed rows, 87 topic labels, 20 Trump-check
  labels), and the check was refilled to 400: on its 63 war posts (was 59)
  0.62 Pearson, 11% sign flips, the model's mean 0.03 below Opus's.
- **Effect:** his war posts and their means don't move (96/111/122/70 by
  phase, means +0.423/+0.358/+0.302/+0.385, topic `either`). His posts with
  text per phase fall from 290/804/996/541 to 273/732/938/501, so his war
  share rises from 33.1/13.8/12.2/12.9% to 35.2/15.2/13.0/14.0% (Haiku label
  alone: 26.9/9.7/8.2/8.5% to 28.6/10.7/8.7/9.2%). X tables and reply
  estimates are unchanged.
- **Rejected:** appending the quoted text to a quote with words of its own
  (the scorers would judge the quoted author's words as the poster's).

## 2026-10-06: X `collect --force` merges into the cache by id

- **Decision:** a forced X run (`collect --force`, timelines and searches)
  merges what it fetched into the cache by id: a post it returns replaces
  its cached version, and the posts it doesn't return stay. Where a post's
  text changes, its Opus and topic labels move to `*_superseded.parquet`
  and its `sentiment_all` row is archived and cleared, as `x-backfill-text`
  does, so `analyze` rescores it and the label runs redo it.
- **Why:** a forced run is capped, and the timeline reaches back only
  ~3,200 posts (search ~7 days), so replacing the cache with it dropped
  paid posts that can't be read again. And the labels are keyed by id, so
  a re-read that changed a post's text kept labels made from the old text.
- **Rejected:** replacing the cache with the forced run (the old
  behaviour); keeping a post's labels across a text change.

## 2026-10-05: Reply labels v2, made with the parent post, replace v1

- **Decision:** `reply-population`, and with it the published audience
  shares and `export-web`, weights the v2 Opus reply labels
  (`settings.REPLY_TEACHER_LABELS_VERSION = "v2"`). v2 labelled the 1,157
  sampled replies with text from the whole reply and the Trump post it
  answers. It asks for the author's position on the war, not the tone,
  and leaves out the author's handle (`stance_local.REPLY_TEACHER_V2_PREFIX`,
  prompt `reply-v2-2026-10-04`). The v1 labels are kept unchanged, as
  history. Still on v1: the mixed-domain distill's training rows
  (`stance_local.reply_label_frame`) and the mixed-vs-posts-only
  comparison in the 2026-09-19 and 2026-09-30 entries. Against v2, on the
  same 267 replies to the two unseen September posts, the posts-only
  model leads instead (0.61 vs 0.55 Pearson; gap interval -0.15 to
  +0.04).
- **Why:** v1 sent the broadcaster prompt only the first 100 characters
  of each reply (423 of its 1,225 labels were cut) and never the post
  being answered, so a reply that only cheered took the sign of the
  cheering. A rough keyword check (replies with an assent word and no war,
  peace, deal or strike word; aggregates only, no reply read): under the
  ceasefire, hold-off and deal posts, v1 put 74% of 87 such replies
  pro-war and 10% anti-war, v2 9% and 59%. Under the September strikes
  post, where cheering backs the strikes, both put them pro-war (86% and
  93% of 28). On the same 1,157 replies v1 and v2 agree only loosely
  (0.55 Pearson, 17% sign flips), and about as loosely where v1 saw the
  whole reply (0.56, 734 replies) as where it saw 100 characters (0.54,
  423). The parent post and the stance question drive the change, not the
  cut.
- **What it changes** (Opus-corrected, replies with text, v1 -> v2): the
  June 14 deal post goes from the largest pro-war share (62.8% pro, 22.4%
  anti) to more anti than pro (30.8% / 42.3%; mean -0.041 [-0.140,
  +0.061]). The May 18 hold-off post's audience becomes the most hawkish
  (53.4% / 38.9% -> 70.4% / 5.2%; mean +0.068 -> +0.372 [+0.293,
  +0.460]). The April 7 "civilisation will die" post's is roughly split
  (39.8% pro, 41.8% anti; mean -0.074 [-0.151, +0.008]). All eight posts: 45.1% pro, 27.9% anti (was
  47.2% / 37.3%). The distilled scorer tracks v2 less well than v1 (0.58
  vs 0.70 Pearson on the same replies) and RoBERTa valence not at all
  (-0.04), so the correction against the labelled sample carries more.
- **Rejected:** keeping v1 (it reads applause for a ceasefire as support
  for the war); relabelling only the 423 cut replies (v1 and v2 disagree
  as much on the replies v1 saw whole).

## 2026-10-05: The Trump-feed scorer is checked against Opus on the feed

- **Decision:** the Trump chart's caption (README and the blog) cites a
  check on his feed instead of the 0.88 measured on held-out X posts: Opus
  labels on 400 random feed posts with text (`teacher-check --source
  trump`, the broadcaster prompt the distilled model learned) against
  `score_opus_distilled`. The published Trump war-post levels stand.
- **Why:** the feed had no Opus labels, and the caption had to say it was
  unchecked. The check: on all 400 posts 0.74 Pearson, 1.5% sign flips,
  the model's mean 0.009 above Opus's; on the 59 war posts 0.61 Pearson,
  10% flips, its mean 0.03 below Opus's (0.398 vs 0.430). The level holds;
  single posts agree less well than on X. Each phase has only 9-20 of
  those war posts, too few to check phase by phase.
- **Rejected:** citing the X holdout's 0.88 for the feed.
- **Refilled 2026-10-06:** 20 of the 400 labels had been made from a bare
  quote link. The refilled check: 1.8% sign flips and the model's mean
  0.007 above Opus's on all 400; on its 63 war posts 0.62 Pearson, 11%
  flips, 0.379 vs 0.410, 11-22 a phase (2026-10-06).

## 2026-10-05: Teacher checks run through the Batch API

- **Decision:** `reply-teacher-check --v2` and `teacher-check --source
  trump` send full runs as Message Batches (`--batch submit|status|collect`,
  half price), with the direct path's prompts, cached-prefix blocks and
  model settings; direct calls stay for pilots. Each check keeps its own
  state file, refuses a submit while a batch is open or uncollected, and
  never resends a cached id. Every batch `collect` (these, `relabel`,
  `topic-label`) also reads a downloaded results file (`--results-file`).
- **Why:** a 16-call direct pilot was billed $0.069, $0.0043 a call. The
  prompt cache engaged for one parent post in eight (the rest fell under
  the cache minimum), so the estimate that cached every parent post was
  too low. At the pilot's rate the 1,157-reply run would have cost about
  $5.07 direct, against $3.44 estimated with every parent post cached. By
  Batch the 1,141 replies left after the pilot cost $2.10, and the Trump
  check's 400 posts $0.70. The SDK's results stream failed on this host for all four
  collects on 2026-10-04/05 (httpx `ReadError`, "Bad file descriptor");
  each was collected from the batch's downloaded `results_url`.
- **Rejected:** the direct API for full runs (twice the price, and the
  prefix cache saved little).

## 2026-10-05: Long X posts backfilled; war-post stance barely moves

- **Decision:** the X tables and figures use the full text of the 2,571
  long posts `x-backfill-text` recovered, and everything made from the cut
  text is redone from it: Opus (`relabel`), Haiku topic labels
  (`topic-label`), and VADER, RoBERTa and Haiku stance (`analyze`,
  `analyze --llm`). All 2,571 were relabelled, not only the war posts
  among them.
- **What ran:** the 2,981 candidates were read by id (a 100-post pilot,
  then 2,881; ≈ $14.90). 2,980 came back: 2,571 longer than the cached
  text (86%, close to the ~90% the length density predicted) and 409
  whole already; 1 was not returned. Before the raw cache was rewritten,
  their `sentiment_all` rows (2,571, holding the only copy of the cut-text
  Haiku scores), Opus labels (2,570) and topic labels (2,571) went to
  `*_superseded.parquet`. The scorers then redid only those posts, plus
  the few they already retry.
- **Effect** (X war posts in the phases, point estimates, before vs after
  on the same posts): tier means move by at most 0.048 under topic
  `either` (anti-war MAGA in expiry/strikes, -0.417 -> -0.465; pro-war
  MAGA in the same phase +0.407 -> +0.444), 0.065 under the Haiku label
  alone and 0.051 under keywords. No tier's mean changes sign under
  `either`, and pro-war MAGA stays above the administration in every
  phase. War shares rise by up to 2.2 points, because the full text shows
  more war content: 4,225 war posts instead of 4,045 (`either`), 929 of
  them backfilled. Retweets stay cut at about 140 characters (no
  expansions, 2026-10-04).
- **Rejected:** relabelling only the war posts among them (the war flag
  itself changes with the full text, and the all-post means use every
  post).

## 2026-10-04: Long X posts are re-read by id; labels from the cut are archived

- **Decision:** `x-backfill-text` re-reads by id (`GET /2/tweets` with
  `note_tweet`, 100 ids a request) the cached originals likely stored cut at
  280 characters, and puts the full text in the raw cache. Candidates: the
  text's length with entities unescaped, a reply's leading mentions and the
  trailing links left out and other links at 23, is 270-280, or 266-269
  ending mid-sentence; posts created after the last collect without
  `note_tweet` (2026-09-18) never are. Every batch is journalled
  (`data/processed/x_backfill_journal.jsonl`) before anything else is
  touched, so no read is bought twice. A changed post's Opus and topic
  labels move to `*_superseded.parquet` (appended, never deleted; a later
  label for the same post is archived too), and so does its `sentiment_all`
  row, cut text and every score, before the row is cleared: it is the only
  copy of the Haiku `score_llm`. `analyze` restores a prior score only onto
  the same text. The refresh order then redoes exactly those posts.
  `training_frame` reads a cleared post back from the archive as it was
  scored, so the teacher check's seeded sample stays the posts it already
  paid for, each with the text its labels saw; a batch submitted before the
  backfill (`relabel status` + `collect`, an old `topic-label collect
  --results-file`) is not collected over the changed posts again.
- **Why:** in the 12,154 cached originals the length runs at ~27 posts per
  character from 240 to 265, then 2,911 sit at 270-280 and 1 above (the cut
  is in code points: X's own weighting, emoji and CJK as 2, puts ~70 over
  280). At the lower density about 300 of the 2,911 would be whole posts, so
  ~90% are cut; at 266-269 only the mid-sentence endings beat the density
  (70 against ~24). 2,981 candidates in all, ~$14.91 to read; about 23 cut
  posts that end a sentence at 266-269 are missed. The direct teacher check
  holds 96 of them, so `teacher-retest` pairs its labels with the archived
  batch labels made from the same cut text.
- **Rejected:** `collect --force` over the old windows (re-buys every post,
  capped, and then replaced the cache; it merges by id since 2026-10-06);
  keeping the old labels by id (a re-fetch
  must not keep scores made from other text); deleting the superseded labels
  or clearing the Haiku scores without a copy (paid data; clearing alone
  would also have moved the teacher-check sample onto ~400 unlabelled
  posts); pinning the teacher-check sample to its cached ids instead (the
  Haiku side of each pair would have been gone); a candidate rule on ending
  alone (cut posts end a sentence about one time in eight).

## 2026-10-04: Retweets and ReTruths count as the account's messaging

- **Decision:** an X retweet or a Truth Social ReTruth counts as a post by
  the account that shared it, scored and counted like its own posts. The
  Truth Social collector now stores a ReTruth's text as `RT @acct: ...` with
  `reblog_of`; before, it kept only the ReTruth's own content, which is empty.
  Stored retweet text is cut at about 140 characters (no expansions, below),
  and 349 retweet/original pairs are both in the data (@POTUS of
  @WhiteHouse, @SecRubio and @StateDept), so that content counts twice
  inside a tier.
- **Why:** what an account chooses to amplify is part of its messaging, and
  for the administration it is most of it: 5,683 of the 17,837 X account
  posts are retweets (32%; 70% of admin), as are 39 of admin's 48 September
  war posts (46 before the long-post backfill, 2026-10-05).
- **Rejected:** dropping retweets, at collection (`exclude=retweets`) or in
  the analysis: that measures authorship, not messaging, and would empty
  @POTUS.
- **Corrected 2026-10-06:** the cached ReTruths already had their text;
  Trump's textless posts were images, videos and quote posts (2026-10-06).

## 2026-10-04: @POTUS stays in the admin tier

- **Decision:** @POTUS stays an admin account.
- **Why:** it is the presidency's official account, and under the retweet
  decision what it amplifies is administration messaging. It is not Trump's
  own voice: all 789 cached posts are retweets, 783 of them of @WhiteHouse.
  His own words are the Truth Social feed, reported on its own.
- **Rejected:** dropping it as a copy of @WhiteHouse; calling it Trump's own
  X account.

## 2026-10-04: Posts and replies with no text leave every denominator

- **Decision:** a post or reply with fewer than 3 characters once links and
  a leading `RT @x: ` are removed (`src/text_rules.py`,
  `settings.MIN_TEXT_CHARS`) has no text. It is never scored and leaves every
  share and mean: `inference.prepare` drops it, `relabel` skips it, and the
  `reply-population` estimand is now the replies with text. Same cut as the
  reply sampler's `media_only`.
- **Why:** an image, a video or a bare link gives the scorers nothing to
  judge, and counting it as an off-topic post moves the war share with how
  often an account posts pictures. Trump's 1,622 textless posts (of 4,360)
  put his war share at 26/8/8/8% by phase; without them it is 33/14/12/13%.
  The old reply method put about 70% of image-only replies on the pro-war
  side. On X, 490 posts leave, nearly all bare links; X war-post stance did
  not change. Replies: 92,306 of the 98,663 unique replies (98,668 rows)
  have text, and the audience across all eight
  posts moved from 46.3% pro-war / 35.0% anti-war to 47.2% / 37.3%.
- **Rejected:** counting them as off-topic (the old behaviour); a placeholder
  score (next entry); imputing them from the reply's valence bucket.
- **Since 2026-10-06:** with his bare quote fallbacks, 1,810 of Trump's
  posts have no text (none a ReTruth), and his war share is 35/15/13/14%
  (2026-10-06).

## 2026-10-04: The distilled scorer no longer scores empty text

- **Decision:** `score_with_distilled` returns NaN for rows without text and
  never sends them to the model. The `"."` stand-in for empty text is gone.
- **Why:** the stand-in scored a constant +0.111, inside the pro-war band
  (above +0.05), for all 1,622 textless Trump posts and the image-only
  replies. Rows scored before keep that value in the parquets; `phases`,
  `reply-population` and `export-web` drop them by the no-text rule.
- **Rejected:** any constant score for no text.

## 2026-10-04: X requests ask for `note_tweet` and `referenced_tweets`, no expansions

- **Decision:** timeline and search requests add `note_tweet` (the full text
  of a post over 280 characters) and `referenced_tweets` (stored as `ref`:
  retweeted, quoted, replied_to) to `tweet_fields`, and ask for no
  expansions.
- **Why:** `text` stops at 280 characters, so about 2,000 cached posts were
  stored and labelled cut there (about 14% of war posts; 32% of the
  religious tier's, 25% of pro-war MAGA's). New pulls get the whole post;
  the cached ones were re-read separately (`x-backfill-text`, 2026-10-04
  above; [STATUS.md](STATUS.md)). X bills per
  resource returned, and how it bills posts returned as expansions is not
  documented, so `expansions=referenced_tweets.id` could add billed reads.
  Without it a retweet's text stays cut at about 140 characters. Measured
  on the 349 retweet/original pairs in the data, that costs little: the
  mean retweet-minus-original Opus score is -0.016 (mean absolute
  difference 0.075).
- **Rejected:** expansions for the full retweet text until their billing is
  known; `exclude=retweets` (first entry).

## 2026-10-04: The reply sample's random draws are frozen

- **Decision:** the random bucket draws behind the Opus-labelled reply
  sample (reply id, post, valence bucket at draw time) live in
  `data/processed/reply_sample_draws.parquet`. `stance` records a new
  post's draws as it samples; `reply-population` reads them instead of
  redrawing. It also dedupes reply ids, and a post with replies in a bucket
  that has no labelled draw comes out NaN, with a `coverage` column; before,
  it was renormalised over the covered buckets, and a post with no labels
  at all got a zero-width interval.
- **Why:** `reply-population` re-ran the draw on the current reply frame
  every time. It still matched the labelled draws, but a reply collection
  that changed a post's frame could have moved the draws off the paid
  labels. A duplicated reply id had inflated the join (1,137 rows for 1,136
  labelled draws).
- **Rejected:** redrawing on every run.

## 2026-09-30: Rescore every reply with the model of record, at its training length

- **Decision:** `score_opus_distilled` for all 98,668 replies and Trump's feed
  is the current `stance_distilled_final_score_opus` (`deb-256-1e5-3`) at 256
  tokens. The old reply scores stay as `score_opus_distilled_v0`, out of every
  series. Scoring defaults to the model's training length from `recipe.txt`,
  and `distill --fit-all` and the sweep refuse to write into a final dir that
  holds another model.
- **Why:** the 83,054 older replies had been scored with the 128-token
  `distill-opus` fit, which the sweep's final fit then replaced in the same
  directory (2026-09-19 05:10 UTC). The column matched no model on disk (0.915
  correlation on untruncated replies, where current-model reruns reproduce
  exactly), and the 15,614 new replies would have mixed two models in one
  series. The two fits are equally good against Opus (0.72 vs 0.71 Pearson
  on 958 labels); corrected reply shares moved by up to 5 points, inside their
  intervals. Scoring at 128 tokens alone moves nothing that matters (Trump's
  phase means by <= 0.01).
- **Rejected:** keeping `v0` for the older replies (its model is gone, so new
  replies cannot join the series); retraining a 128-token fit to match it (GPU
  training is not bit-reproducible); switching to `score_mixed_distilled`
  (better on the two unseen posts, 0.66 vs 0.60 Pearson, but the gap's CI
  includes zero).

## 2026-09-25: Off-box backup to S3, append-only

- **Decision:** `backup` syncs `data/` to a versioned bucket (homelab-infra
  `terraform/iran-sentiment-backups.tf`) with no `--delete` and a writer that
  cannot delete; models go to Glacier IR. Run by hand after every paid run.
- **Why:** the raw pulls and paid labels existed only on dkbl1, and the host's
  restic drive had been unplugged since April. Same pattern as quant.
- **Rejected:** relying on the host restic backup alone.

## 2026-09-23: Report war-post stance, not all-post means

- **Decision:** findings use war posts only (keyword or Haiku topic label,
  `TOPIC_SOURCE = "either"`), with account-day block-bootstrap intervals and a
  shift-share split, and every finding is checked under keyword, label and
  either.
- **Why:** the stance prompt makes Opus give off-topic posts ("Deport them!",
  "Amen") a stance from the author, so all-post means mostly track how much a
  camp talked about the war. On war posts the MAGA split is ~1.1 points, not
  the 0.48 the all-post means showed.
- **Rejected:** all-post means as the headline; the keyword pattern alone
  (it misses about half the war posts).

## 2026-09-20: Data moves to the cluster by rsync, never `kubectl cp`

- **Decision:** `scripts/k8s/sync-data.sh`: one rate-capped rsync over SSH
  straight into the PVC's directory on dkbl2, checksum-verified afterwards.
- **Why:** on 2026-09-19 dkbl1 hard-powered off during a `kubectl cp` pull (a
  1.7 GB stream through the API server, then a burst of one-process-per-file
  copies), leaving 0-byte and truncated model files. Bursty load is the known
  trigger (homelab-infra `docs/dkbl1-cstate.md`).
- **Rejected:** `kubectl cp` for anything bulk.

## 2026-09-19: Opus-taught DeBERTa scores the replies; the mixed-domain retrain does not

- **Decision:** `score_opus_distilled` (DeBERTa-v3-large, the 256-token sweep
  winner, CV 0.869 vs Opus) is the reply scorer of record, and reply
  population shares are corrected against the Opus-labelled sample
  (`reply-population`).
- **Why:** on 958 Opus-labelled replies the model reaches only 0.71 Pearson and
  64% sign agreement and leans ~8 points pro-war. Retraining with those
  replies mixed in (`score_mixed_distilled`) was no better on replies and
  slightly worse on posts.
- **Rejected:** `score_mixed_distilled` (kept as a comparison column);
  uncorrected distilled shares.

## 2026-09-18: Claude Opus 5 is the stance of record

- **Decision:** relabel every post with Opus 5 at low effort through the Batch
  API (`relabel`, ~$31 for 19.5k posts); `score_opus` is
  `settings.STANCE_SCORE_COL`.
- **Why:** a 497-post teacher check showed Haiku failing on `maga_prowar`
  (0.34 Pearson vs Opus, 24% sign flips): it reads vicious hawkish posts as
  anti-war and praise of peace as pro-war. A model distilled from Haiku
  labels topped out at 0.79 Pearson because the labels were the ceiling;
  Opus-taught, the same recipe reaches 0.88.
- **Rejected:** Haiku as teacher; open local LLMs with the same prompt
  (Qwen2.5-7B / Qwen3-8B, 4-bit: 0.47-0.59 Pearson, and thinking mode took
  2.6 h for 400 posts with 9% unparseable); the direct API (Batch is half
  price).

## 2026-09-18: GPU experiments are one-shot kustomize Jobs on dkbl2

- **Decision:** each experiment is a Job under `k8s/jobs/`, image built
  in-cluster and pinned by git sha, data on a local-path PVC on dkbl2. The
  pipeline itself stays on the host venv; nothing is scheduled, and the
  namespace is deleted when experiments end (done 2026-09-21).
- **Why:** quant tenant conventions (homelab-infra `docs/k8s-workloads.md`);
  the GPU is on dkbl2. `collect` costs money per run, so it stays manual.
- **Rejected:** a long-lived "workspace pod" with code and data copied in by
  kubectl; a CronJob for `collect`.

## 2026-09-16: Truth Social replies through our own v2 walker and a saved token

- **Decision:** `collect-replies` walks `/api/v2/statuses/:id/context/descendants`
  itself; `ts-login` handles the new-device security-code check once and
  saves `TRUTHSOCIAL_TOKEN`.
- **Why:** the v1 descendants endpoint truthbrush uses is dead, and
  `/context` is blocked by Cloudflare even with auth. See
  [truthsocial-api.md](truthsocial-api.md).
- **Rejected:** truthbrush's reply pagination.

## 2026-09-16: Gap-fill slicing and a per-run budget gate for X

- **Decision:** long gaps are walked oldest-slice-first in 14-day windows with
  the account cap shared across slices; `collect --estimate` prints the
  maximum spend from the cache; a real run refuses to start above
  `X_RUN_BUDGET_USD`; prolific accounts are sampled with
  `ACCOUNT_CAP_OVERRIDES`.
- **Why:** the timeline endpoint is newest-first, so one capped fetch over a
  multi-month gap keeps the newest N and silently drops the rest.
- **Rejected:** one capped fetch per account per run.
- **Superseded** on 2026-10-31: 35-hour windows with per-window caps replace
  the 14-day slices and their equal shares.

## 2026-04-20: LLM stance for the religious tier; CPU guardrails for RoBERTa

- **Decision:** `religious_authority` is always scored with an LLM stance
  model. RoBERTa runs batched (16), thread-capped (2), checkpointed inside the
  loop, under an RSS ceiling, with explicit model cleanup.
- **Why:** on 797 religious posts RoBERTa scored @Pontifex +0.36 where the LLM
  gave -0.50 (tier +0.26 vs -0.24): faith-based peace rhetoric is lexically
  positive. Secular anti-war voices were fine (@SenSanders differed by 0.06),
  so the fix is category-specific. The host powered off twice during
  `analyze`: first OOM on unbatched RoBERTa, then a thermal or power trip
  with all cores saturated.
- **Rejected:** trusting valence models for stance on faith-based voices;
  unbatched inference, then batch size 32.

## 2026-04: Hard caps, caching and estimates on paid APIs

- **Decision:** per-resource caps in `config/settings.py`, per-account JSONL
  caches that are skipped by default (`--force` to re-fetch), and a printed
  maximum spend before any paid run.
- **Why:** a single prolific account (@marklevinshow, 2,544 tweets, ~$13) plus
  a few others spent a $25 X top-up in one run before the rest were reached.
- **Rejected:** uncapped fetches; relying on X's 24-hour read dedup for
  budget planning.

## 2026-04: One CLI, config-driven, no one-off scripts

- **Decision:** every capability is a subcommand of `src/cli.py`, which stays
  thin over importable modules; tunables and lists live in `config/`.
- **Why:** early iterations left eight throwaway scripts in the repo root
  (`collect_missing.py`, `merge_and_rerun.py`, ...), and the user asked for
  reusable, config-driven code.
- **Rejected:** standalone scripts per task.
