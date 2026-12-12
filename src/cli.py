"""
CLI entrypoint for the iran-sentiment pipeline.

Commands:
  test            Verify X API credentials with a tiny request
  collect         Collect tweets from all configured X accounts + searches
  x-counts        X's own post counts per query (counts/all); --report is free
  x-archive probe Does full-archive search work here, with retweets? (paid, tiny)
  x-archive fill  Fill the X cache's holes from search/all on collect's grid (paid)
  collect-truth   Collect Truth Social posts from configured accounts
  collect-replies Collect Truth Social replies for tracked Trump posts
  analyze         Run sentiment scoring on cached raw data
  visualize       Generate all figures from scored data
  summary         Print stats tables (by account, tier, and weekly trend)
  event-study     Per-post reply stats + event-window broadcaster deltas
  stance          LLM stance classification on a stratified reply sample
  reply-label     Opus reply labels by job (v2b, cat-v2, v2-fresh), Batch API (paid)
  reply-fresh-sample  Draw and freeze the fresh random reply sample (free)
  reply-loyalty   Opus stance by replier loyalty tier, high minus low (free)
  reply-crowd     Same accounts or a different crowd? Returners, the crowd split (free)
  status          Report what's been collected and what's missing
  run-all         Full pipeline: collect → analyze → visualize → summary
"""

import contextlib
import json
import logging
import sys

import click
import pandas as pd

from config import settings
from config.accounts import X_ACCOUNTS, SEARCH_TERMS, TRUTH_SOCIAL_ACCOUNTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("iran-sentiment")


@click.group()
def main():
    """Iran War Sentiment Analysis Pipeline."""
    settings.ensure_dirs()


# ── test ────────────────────────────────────────────────────────────

@main.command()
def test():
    """Sanity-check the X API credentials (one User lookup, ~$0.010)."""
    from src.collectors.x_collector import get_client

    client = get_client()
    user = client.get_user(username="POTUS")
    if user.data:
        click.secho(f"✓ API OK — @POTUS resolves to id={user.data.id}", fg="green")
    else:
        click.secho("✗ API reachable but @POTUS lookup failed", fg="red")
        sys.exit(1)


# ── collect ─────────────────────────────────────────────────────────


def _only_accounts(ctx, param, value: str | None) -> dict[str, list[str]]:
    """--only: X_ACCOUNTS cut to the comma-separated handles (any case, a
    leading @ allowed), tiers kept, empty tiers dropped. Only a missing
    --only means every account: an empty value (`--only "$UNSET"`) is
    refused, never widened to a full paid run."""
    if value is None:
        return X_ACCOUNTS
    known = {h.lower(): h for hs in X_ACCOUNTS.values() for h in hs}
    wanted = [w for w in (h.strip().lstrip("@").lower() for h in value.split(",")) if w]
    if not wanted:
        raise click.BadParameter(f"no handles given ({value!r})")
    unknown = [h for h in wanted if h not in known]
    if unknown:
        raise click.BadParameter(f"not in config/accounts.py: {', '.join(unknown)}")
    keep = {known[h] for h in wanted}
    return {
        t: [h for h in hs if h in keep]
        for t, hs in X_ACCOUNTS.items()
        if any(h in keep for h in hs)
    }


@main.command()
@click.option(
    "--force",
    is_flag=True,
    help="Re-fetch the whole window (paid reads) and merge it into the cache by id",
)
@click.option("--no-search", is_flag=True, help="Skip keyword searches")
@click.option(
    "--estimate",
    is_flag=True,
    help="Print the per-account plan and maximum cost, then exit (no API calls)",
)
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt")
@click.option(
    "--only",
    "accounts",
    metavar="HANDLES",
    callback=_only_accounts,
    help="Comma-separated handles from config/accounts.py: plan and collect only "
    "these (searches still run unless --no-search)",
)
def collect(
    force: bool,
    no_search: bool,
    estimate: bool,
    yes: bool,
    accounts: dict[str, list[str]] | None = None,
):
    """Collect tweets from all configured X accounts (caches per-account).

    Incremental: each account fetches only tweets newer than its cache,
    walked oldest first in GAP_FILL_WINDOW_HOURS windows; sampled accounts
    keep the newest ACCOUNT_WINDOW_CAPS posts per window, others read
    everything up to their cap. The plan below is a MAXIMUM -- accounts
    that posted less than their cap cost less.
    """
    with _x_cache_lock(estimate):
        _collect(force, no_search, estimate, yes, X_ACCOUNTS if accounts is None else accounts)


@contextlib.contextmanager
def _x_cache_lock(estimate: bool):
    """Hold x_collector.cache_lock through a paid X run, planned under it;
    exit 1 at once if another run holds it. An estimate only reads."""
    from src.collectors.x_collector import CacheBusy, cache_lock

    with contextlib.ExitStack() as stack:
        if not estimate:
            try:
                stack.enter_context(cache_lock())
            except CacheBusy as e:
                click.secho(f"Refusing: {e}.", fg="red")
                raise SystemExit(1) from None
        yield


def _collect(
    force: bool, no_search: bool, estimate: bool, yes: bool, accounts: dict[str, list[str]]
):
    from src.collectors.x_collector import collect_all, estimate_run

    plan = estimate_run(accounts, None if no_search else SEARCH_TERMS, force=force)

    click.echo(
        f"\n  {'account':<23}{'cached':>7}{'from':>18}{'mode':>8}{'h':>5}{'windows':>9}"
        f"{'cap/win':>9}{'per14d':>8}{'max reads':>11}{'max $':>8}"
    )
    for p in plan["accounts"]:
        label = f"@{p['handle']}"
        if p["skip_reason"]:
            click.echo(f"  {label:<23}{p['cached']:>7}  {p['skip_reason']}")
            continue
        start, end = p["window"]
        if p["mode"] == "sample":
            gap_h = (end - start).total_seconds() / 3600
            mode, per_win = "sample", str(p["window_cap"])
            per14d = f"{p['max_reads'] * 336 / gap_h:.1f}"
        else:
            mode, per_win, per14d = "all", "all", "-"
        frm = start.strftime("%Y-%m-%d %H:%M")
        click.echo(
            f"  {label:<23}{p['cached']:>7}{frm:>18}{mode:>8}{p['hours']:>5}"
            f"{len(p['slices']):>9}{per_win:>9}{per14d:>8}{p['max_reads']:>11}"
            f"{p['max_cost_usd']:>8.2f}"
        )
    for s in plan["searches"]:
        label = f"search:{s['query']}"
        click.echo(
            f"  {label:<23}{'':>7}{'last 7d':>18}{'search':>8}{'':>5}{'':>9}{'':>9}"
            f"{'':>8}{s['max_reads']:>11}{s['max_cost_usd']:>8.2f}"
        )
    click.echo(
        f"\nMaximum this run: {plan['max_reads']} reads + {plan['lookups']} user lookups "
        f"≈ ${plan['max_cost_usd']:.2f}"
        f"  (budget settings.X_RUN_BUDGET_USD = ${settings.X_RUN_BUDGET_USD:.2f})"
    )

    if estimate:
        return

    if plan["max_cost_usd"] > settings.X_RUN_BUDGET_USD:
        click.secho(
            f"Refusing: plan maximum ${plan['max_cost_usd']:.2f} exceeds X_RUN_BUDGET_USD "
            f"${settings.X_RUN_BUDGET_USD:.2f}. Lower MAX_TWEETS_PER_USER / "
            f"ACCOUNT_CAP_OVERRIDES / ACCOUNT_WINDOW_CAPS, trim config/accounts.py, use "
            f"--only or --no-search, or raise the budget deliberately in config/settings.py.",
            fg="red",
        )
        raise SystemExit(1)

    if not yes and not click.confirm("Proceed?", default=False):
        click.echo("Aborted.")
        return

    summary = collect_all(
        accounts,
        search_terms=None if no_search else SEARCH_TERMS,
        force=force,
    )

    total = sum(summary.values())
    click.echo(f"\nCollected {total} total tweets across {len(summary)} sources:")
    for name, count in sorted(summary.items(), key=lambda x: -x[1]):
        click.echo(f"  {name}: {count}")


# ── x-backfill-text ─────────────────────────────────────────────────

@main.command("x-backfill-text")
@click.option("--estimate", is_flag=True, help="Count and price the reads, then exit (no API call)")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="Pilot: read only the first N posts still to check")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt")
def x_backfill_text_cmd(estimate: bool, limit: int | None, yes: bool):
    """Re-read the cached X posts stored cut at 280 characters (collected
    before note_tweet was requested) by id, and put their full text in the
    raw cache. Their Opus and topic labels and their sentiment_all scores
    move to *_superseded.parquet, so the refresh order (analyze,
    relabel, topic-label) redoes exactly them. Paid: one X read per post
    returned. A killed run resumes from the journal; a run with nothing left
    to read only applies it (free)."""
    with _x_cache_lock(estimate):
        _x_backfill_text(estimate, limit, yes)


def _x_backfill_text(estimate: bool, limit: int | None, yes: bool):
    from src.collectors import x_backfill as xb

    p = xb.plan(limit)
    t = xb.tier_table(p)
    click.echo(f"\n{len(p['candidates'])} cached originals likely cut at 280 characters, "
               f"{p['checked']} already checked (journal {xb.journal_path().name})")
    click.echo(f"\n{'tier / account':26s}{'likely cut':>11s}{'war posts':>10s}{'to read':>9s}")
    for tier, g in t.groupby("tier"):
        click.echo(f"{tier:26s}{g['candidates'].sum():>11d}{g['war'].sum():>10d}{g['to_read'].sum():>9d}")
        for r in g.itertuples():
            click.echo(f"  @{r.user:23s}{r.candidates:>11d}{r.war:>10d}{r.to_read:>9d}")
    click.echo(f"{'all':26s}{t['candidates'].sum():>11d}{t['war'].sum():>10d}{t['to_read'].sum():>9d}")
    click.echo(f"\nThis run: {p['reads']} reads ≈ ${p['max_cost_usd']:.2f} at "
               f"${settings.X_READ_COST_USD} per post (cap X_BACKFILL_MAX_READS = "
               f"{settings.X_BACKFILL_MAX_READS}, budget X_RUN_BUDGET_USD = "
               f"${settings.X_RUN_BUDGET_USD:.2f}); war posts by topic={settings.TOPIC_SOURCE}")
    if estimate:
        return
    if p["reads"] > settings.X_BACKFILL_MAX_READS:
        click.secho(f"Refusing: {p['reads']} reads is over X_BACKFILL_MAX_READS; use --limit "
                    f"or raise the cap deliberately in config/settings.py.", fg="red")
        raise SystemExit(1)
    if p["max_cost_usd"] > settings.X_RUN_BUDGET_USD:
        click.secho(f"Refusing: ${p['max_cost_usd']:.2f} exceeds X_RUN_BUDGET_USD "
                    f"${settings.X_RUN_BUDGET_USD:.2f}.", fg="red")
        raise SystemExit(1)

    failed = None
    if p["reads"]:
        if not yes and not click.confirm("Proceed?", default=False):
            click.echo("Aborted.")
            return
        import requests
        import tweepy

        from src.collectors.x_collector import get_client
        try:
            s = xb.lookup(get_client(), p["todo"])
            click.echo(f"\nRead {s['returned']} posts in {s['requests']} requests "
                       f"(≈ ${s['returned'] * settings.X_READ_COST_USD:.2f}): {s['long']} long, "
                       f"{s['missing']} not returned")
        except (tweepy.errors.TweepyException, requests.exceptions.RequestException) as e:
            failed = e  # what was journalled before the error still gets applied
            click.secho(f"\nLookup stopped: {e}. Rerun to resume from the journal.", fg="red")
        except xb.NoNoteTweet as e:
            failed = e
            click.secho(f"\nLookup stopped: {e} Find out why before a rerun, which buys those "
                        f"reads again.", fg="red")

    a = xb.apply()
    click.echo(f"\nJournal: {a['checked']} checked, {a['long']} long, {a['missing']} not returned. "
               f"Applied {a['changed']} new full texts ({a['already_applied']} were already in), "
               f"{a['files_rewritten']} raw files rewritten, {a['sentiment_rows_cleared']} "
               f"sentiment_all rows cleared ({a['sentiment_rows_archived']} archived); "
               f"labels moved to *_superseded: {a['labels_moved']}")
    if a["drifted"]:
        click.secho(f"{len(a['drifted'])} cached posts changed since they were checked; left alone.",
                    fg="yellow")
    n, usd = xb.relabel_cost()
    if n:
        click.echo(f"Opus relabel owed on {n} backfilled posts ≈ ${usd:.2f} by Batch at their "
                   f"full length (`relabel estimate` prices average posts). Next: analyze, "
                   f"relabel estimate|submit|status|collect|merge, topic-label "
                   f"estimate|submit|status|collect, phases, export-web, backup.")
    if failed:
        raise SystemExit(1)


# ── x-counts ────────────────────────────────────────────────────────

_UTC_FORMATS = ["%Y-%m-%d", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"]


@main.command("x-counts")
@click.option(
    "--only",
    "accounts",
    metavar="HANDLES",
    callback=_only_accounts,
    help="Comma-separated handles from config/accounts.py: count (or report) only these",
)
@click.option("--no-accounts", is_flag=True, help="Skip the from:<handle> queries")
@click.option("--terms", is_flag=True, help="Also count the SEARCH_TERMS")
@click.option(
    "--query", "raw_query", default=None, help="One raw query more, e.g. 'from:VP is:retweet'"
)
@click.option(
    "--start",
    type=click.DateTime(_UTC_FORMATS),
    default=None,
    help="UTC (default COLLECTION_START)",
)
@click.option("--end", type=click.DateTime(_UTC_FORMATS), default=None, help="UTC (default now)")
@click.option(
    "--granularity",
    type=click.Choice(["minute", "hour", "day"]),
    default=None,
    help="Bucket size (default X_COUNTS_GRANULARITY, hour)",
)
@click.option("--force", is_flag=True, help="Refetch ranges already cached")
@click.option(
    "--estimate", is_flag=True, help="Print the requests and cost, then exit (no API call)"
)
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt")
@click.option(
    "--report",
    is_flag=True,
    help="Free: the cached counts against the collect windows and the X cache",
)
@click.option(
    "--manifest",
    "manifests",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False),
    help="With --report: these x_sampling manifests (default every windows_*.jsonl)",
)
def x_counts_cmd(
    accounts,
    no_accounts,
    terms,
    raw_query,
    start,
    end,
    granularity,
    force,
    estimate,
    yes,
    report,
    manifests,
):
    """X's own post counts per query (GET /2/tweets/counts/all: $0.010 a
    request, up to 31 days a request at any granularity), cached in
    data/raw/x_counts/. A range already cached at the same granularity is
    not fetched again unless --force. --report reads them, free: X's count
    against what each collect window got, and against the cache by month."""
    accounts = X_ACCOUNTS if accounts is None else accounts
    granularity = granularity or settings.X_COUNTS_GRANULARITY
    start = start or settings.COLLECTION_START
    end = end or settings.COLLECTION_END
    if report:
        flags = {
            "--force": force,
            "--estimate": estimate,
            "--yes": yes,
            "--terms": terms,
            "--query": raw_query,
            "--no-accounts": no_accounts,
        }
        bad = [f for f, on in flags.items() if on]
        if bad:
            raise click.UsageError(f"--report reads the cache only: drop {', '.join(bad)}")
        from src.collectors import x_counts as xcn

        for line in xcn.report_lines(accounts, manifests or None, start, end, granularity):
            click.echo(line)
        return
    if manifests:
        raise click.UsageError("--manifest goes with --report")
    with _x_cache_lock(estimate):
        _x_counts(
            None if no_accounts else accounts,
            terms,
            raw_query,
            start,
            end,
            granularity,
            force,
            estimate,
            yes,
        )


def _x_counts(accounts, terms, raw_query, start, end, granularity, force, estimate, yes):
    from src.collectors import x_counts as xcn

    queries = xcn.build_queries(accounts, SEARCH_TERMS if terms else None, raw_query)
    if not queries:
        raise click.UsageError("nothing to count: --no-accounts needs --terms or --query")
    plan = xcn.plan_run(queries, start, end, granularity, force=force)
    click.echo("")
    for line in xcn.plan_lines(plan):
        click.echo(line)
    if estimate:
        return
    if plan["pages"] > settings.X_COUNTS_MAX_REQUESTS:
        click.secho(
            f"Refusing: {plan['pages']} requests is over X_COUNTS_MAX_REQUESTS; use "
            f"--only or a shorter range, or raise the cap deliberately in "
            f"config/settings.py.",
            fg="red",
        )
        raise SystemExit(1)
    if plan["max_cost_usd"] > settings.X_RUN_BUDGET_USD:
        click.secho(
            f"Refusing: maximum ${plan['max_cost_usd']:.2f} exceeds X_RUN_BUDGET_USD "
            f"${settings.X_RUN_BUDGET_USD:.2f}.",
            fg="red",
        )
        raise SystemExit(1)
    if not plan["pages"]:
        click.echo("Nothing to fetch: every range is cached (--force refetches).")
        return
    if not yes and not click.confirm("Proceed?", default=False):
        click.echo("Aborted.")
        return
    import requests
    import tweepy

    cap = xcn.RequestCap(plan["max_requests"], settings.X_COUNTS_REQUEST_DELAY_S)
    failed = None
    try:
        client = xcn.get_client()
        for p in plan["queries"]:
            if not p["pages"]:
                continue
            r = xcn.fetch_query(client, p, cap)
            note = "" if r["complete"] else f" -- INCOMPLETE: {r['stopped']}"
            click.echo(
                f"  {r['query']}: {r['requests']} requests, {r['total']} posts counted{note}"
            )
    except xcn.XRefused as e:
        failed = f"{e}. No further requests were made{e.hint}"
    except xcn.RunCapReached as e:
        failed = f"{e}; the pages before it are cached, rerun to fetch the rest"
    except (tweepy.errors.TweepyException, requests.exceptions.RequestException) as e:
        failed = f"{e}; the pages before it are cached, rerun to fetch the rest"
    click.echo(
        f"\n{cap.used} requests ≈ ${cap.used * settings.X_COUNTS_ALL_COST_USD:.2f}. "
        f"Next: x-counts --report (free), backup."
    )
    if failed:
        click.secho(f"Stopped: {failed}.", fg="red")
        raise SystemExit(1)


# ── x-archive ───────────────────────────────────────────────────────


@main.group("x-archive")
def x_archive():
    """X full-archive search (GET /2/tweets/search/all): `probe` (does it
    work here, retweets included?) and `fill` (the cache's holes on
    collect's 35 h grid)."""


@x_archive.command("probe")
@click.option(
    "--estimate",
    is_flag=True,
    help="Print the probe days and the maximum, then exit (no API call)",
)
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt")
@click.option(
    "--force",
    is_flag=True,
    help="Run again although a finished probe is saved (its files are set aside)",
)
def x_archive_probe_cmd(estimate: bool, yes: bool, force: bool):
    """Ask search/all for two whole UTC days of X_ARCHIVE_PROBE_HANDLE that
    the cache holds whole (Feb and Sep, retweets and originals both) and
    compare id for id; count the account's posts per day with and without
    is:retweet (counts/all). At most $0.12. A finished probe is saved and
    reused, free, unless --force."""
    with _x_cache_lock(estimate):
        _x_archive_probe(estimate, yes, force)


def _x_archive_probe(estimate: bool, yes: bool, force: bool):
    from src.collectors import x_archive as xa
    from src.collectors import x_counts as xcn

    try:
        p = xa.plan_probe(force=force)
    except xa.NoProbeWindow as e:
        click.secho(f"Refusing: {e}.", fg="red")
        raise SystemExit(1) from None
    click.echo(f"\nProbe days for @{p['handle']} (whole UTC days the cache holds whole):")
    for line in xa.window_lines(p["windows"]):
        click.echo(line)
    if p["reuse"]:
        click.echo(
            f"\nA finished probe is saved ({xa.state_path(p['handle']).name}): no call; "
            f"--force runs it again."
        )
        for line in xa.report_lines(p["state"]):
            click.echo(line)
        return
    counts = p["requests"] - len(p["searches"])
    click.echo(
        f"\nThis run: {len(p['searches'])} search/all requests (up to {p['max_reads']} "
        f"posts at ${settings.X_READ_COST_USD} each) + {counts} counts/all requests at "
        f"${settings.X_COUNTS_ALL_COST_USD:.3f}: at most ${p['max_cost_usd']:.2f} "
        f"(budget X_RUN_BUDGET_USD = ${settings.X_RUN_BUDGET_USD:.2f})"
    )
    if estimate:
        return
    if p["max_cost_usd"] > settings.X_RUN_BUDGET_USD:
        click.secho(
            f"Refusing: ${p['max_cost_usd']:.2f} exceeds X_RUN_BUDGET_USD "
            f"${settings.X_RUN_BUDGET_USD:.2f}.",
            fg="red",
        )
        raise SystemExit(1)
    if p["requests"] and not yes and not click.confirm("Proceed?", default=False):
        click.echo("Aborted.")
        return
    import requests
    import tweepy

    try:
        state = xa.run_probe(xcn.get_client() if p["requests"] else None, p)
    except xcn.XRefused as e:  # a 403 is a result inside run_probe; this is 401 / usage cap
        click.secho(
            f"\nProbe stopped: {e}. No further requests were made{e.hint}. The steps "
            "done are saved; rerun to resume.",
            fg="red",
        )
        raise SystemExit(1) from None
    except (
        tweepy.errors.TweepyException,
        requests.exceptions.RequestException,
        xcn.RunCapReached,
    ) as e:
        click.secho(f"\nProbe stopped: {e}. The steps done are saved; rerun to resume.", fg="red")
        raise SystemExit(1) from None
    for line in xa.report_lines(state):
        click.echo(line)
    if not state["complete"]:
        click.secho(
            "\nProbe unfinished: a counts step did not cover its range (above). The steps "
            "done are saved; rerun to resume (--estimate shows what is left).",
            fg="red",
        )
        raise SystemExit(1)


@x_archive.command("fill")
@click.option(
    "--estimate",
    is_flag=True,
    help="Print the plan, the expected cost, the ceiling and the run maximum, then exit "
    "(no API call, no credentials)",
)
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt")
@click.option(
    "--force",
    is_flag=True,
    help="Plan windows marked done again (each planned account's fill state is first kept "
    "aside, never deleted); held and set-aside posts are still never bought again",
)
@click.option(
    "--only",
    "accounts",
    metavar="HANDLES",
    callback=_only_accounts,
    help="Comma-separated handles from config/accounts.py: plan and fill only these",
)
@click.option(
    "--since",
    type=click.DateTime(_UTC_FORMATS),
    default=None,
    help="UTC: only windows starting at or after this (default COLLECTION_START)",
)
@click.option(
    "--until",
    type=click.DateTime(_UTC_FORMATS),
    default=None,
    help="UTC: only windows starting before this (default the end of ANALYSIS_END)",
)
@click.option(
    "--scope",
    type=click.Choice(["below", "empty"]),
    default="below",
    show_default=True,
    help="below: every window under its target; empty: only windows holding nothing",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="Only the first N windows in plan order (window start, then handle)",
)
def x_archive_fill_cmd(estimate, yes, force, accounts, since, until, scope, limit):
    """Fill the X cache's holes from search/all ($0.005 a post returned) on
    collect's 35 h window grid, extended back to COLLECTION_START, with
    collect's per-window rule: a sampled account's window up to its cap, a
    take-all account's window up to X's count (the x-counts hour buckets).
    Held posts bound every request by id, so none is bought again; a window
    reads at most its need + X_ARCHIVE_FILL_WINDOW_SLACK and all fill runs
    together at most X_ARCHIVE_FILL_MAX_USD. Resumable: windows done are
    skipped on a rerun."""
    if since and until and since >= until:
        raise click.UsageError("--since must be before --until")
    with _x_cache_lock(estimate):
        _x_archive_fill(
            X_ACCOUNTS if accounts is None else accounts,
            since,
            until,
            scope,
            limit,
            estimate,
            yes,
            force,
        )


def _x_archive_fill(accounts, since, until, scope, limit, estimate, yes, force):
    from src.collectors import x_archive_fill as xf
    from src.collectors import x_counts as xcn

    try:
        plan = xf.plan_fill(
            accounts, since=since, until=until, scope=scope, force=force, limit=limit
        )
    except xf.CountsMissing as e:
        click.secho(f"Refusing: {e}.", fg="red")
        raise SystemExit(1) from None
    click.echo("")
    for line in xf.estimate_lines(plan):
        click.echo(line)
    if estimate:
        return
    if plan["refusal"]:
        click.secho(f"Refusing: {plan['refusal']}.", fg="red")
        raise SystemExit(1)
    if not plan["windows"]:
        return
    if not yes and not click.confirm("Proceed?", default=False):
        click.echo("Aborted.")
        return
    res = xf.run_fill(xcn.get_client(), plan)
    for line in xf.result_lines(res):
        click.echo(line)
    if res["error"]:
        click.secho(f"Stopped: {res['error']}.", fg="red")
        raise SystemExit(1)


# ── ts-login ────────────────────────────────────────────────────────

@main.command("ts-login")
@click.option("--deliver", type=click.Choice(["email", "sms"]), default=None,
              help="After a new-device challenge, ask for the code via this method")
@click.option("--challenge-id", default=None, help="challenge_id printed by an earlier run")
@click.option("--code", default=None, help="The security code you received")
def ts_login_cmd(deliver: str | None, challenge_id: str | None, code: str | None):
    """Log in to Truth Social once and save the token to .env.

    Handles the new-device security-code check:

      ts-login                      -> token saved, or prints challenge_id + methods
      ts-login --deliver email      -> asks the server to send the code (prints reply)
      ts-login --challenge-id X --code 123456 -> verifies, saves TRUTHSOCIAL_TOKEN
    """
    import os
    from dotenv import load_dotenv
    from src.collectors.truthsocial_collector import (
        SecurityCodeRequired, request_token, request_security_code_delivery,
        verify_security_code, save_token_to_env,
    )
    load_dotenv(override=True)
    username = os.environ.get("TRUTHSOCIAL_USERNAME") or os.environ.get("TRUTH_SOCIAL_USERNAME")
    password = os.environ.get("TRUTHSOCIAL_PASSWORD") or os.environ.get("TRUTH_SOCIAL_PASSWORD")
    if not username or not password:
        click.secho("Set TRUTHSOCIAL_USERNAME and TRUTHSOCIAL_PASSWORD in .env first.", fg="red")
        sys.exit(1)

    if challenge_id and code:
        token = verify_security_code(username, password, challenge_id, code)
        path = save_token_to_env(token)
        click.secho(f"Verified. TRUTHSOCIAL_TOKEN saved to {path} ({len(token)} characters)", fg="green")
        click.echo("Re-encrypt secrets.env if you keep .env under sops.")
        return

    click.echo(f"Authenticating as @{username}...")
    try:
        token = request_token(username, password)
    except SecurityCodeRequired as ch:
        click.secho("New-device security code required.", fg="yellow")
        click.echo(f"  challenge_id: {ch.challenge_id}")
        for m in ch.delivery_methods:
            click.echo(f"  method: {m.get('kind')}  -> {m.get('value')}")
        if not deliver:
            click.echo("\nNext: python -m src.cli ts-login --deliver email   (or sms)")
            return
        resp = request_security_code_delivery(username, password, ch.challenge_id, deliver)
        click.echo(f"\nDelivery request -> HTTP {resp.status_code}: {resp.text[:400]}")
        if resp.status_code == 200:
            click.echo(f"\nWhen the code arrives:\n  python -m src.cli ts-login "
                       f"--challenge-id {ch.challenge_id} --code <CODE>")
        else:
            click.secho(
                "\nThe server rejected the delivery request. The shape mirrors the "
                "web app's sign-in modal (settings.py, security-code flow); if Truth "
                "Social changed it, capture the /oauth/v2/choose_delivery_method call "
                "from DevTools > Network on truthsocial.com and compare.", fg="yellow")
        return
    path = save_token_to_env(token)
    click.secho(f"Logged in. TRUTHSOCIAL_TOKEN saved to {path} ({len(token)} characters)", fg="green")


# ── probe-auth ──────────────────────────────────────────────────────

@main.command("probe-auth")
@click.option("--post-id", default="116363336033995961",
              help="Truth Social post ID to probe (default: 'civilisation_dies')")
def probe_auth_cmd(post_id: str):
    """One-shot test: authenticate to Truth Social and fetch replies for one post."""
    import os
    from dotenv import load_dotenv
    from curl_cffi import requests as cffi_requests

    load_dotenv(override=True)

    ts_base = "https://truthsocial.com"
    api_base = f"{ts_base}/api/v1"

    username = os.environ.get("TRUTH_SOCIAL_USERNAME")
    password = os.environ.get("TRUTH_SOCIAL_PASSWORD")
    if not username or not password:
        click.secho(
            "Set TRUTHSOCIAL_USERNAME and TRUTHSOCIAL_PASSWORD in .env first.",
            fg="red",
        )
        sys.exit(1)

    saved = os.environ.get("TRUTHSOCIAL_TOKEN")
    if saved:
        click.echo("Using TRUTHSOCIAL_TOKEN from .env (run ts-login to refresh)")
    click.echo(f"Authenticating as @{username}...")

    # Use the same client creds and endpoint that truthbrush uses —
    # see settings.TRUTH_SOCIAL_WEB_CLIENT_ID / SECRET. These are public
    # web-app values (not user secrets); the v2 endpoint + JSON body +
    # the bundled client ID is the combination that actually works
    # (earlier attempts with /oauth/token + form-encoded data +
    # self-registered app all returned 403).
    r = None if saved else cffi_requests.post(
        f"{ts_base}/oauth/v2/token",
        json={
            "client_id": settings.TRUTH_SOCIAL_WEB_CLIENT_ID,
            "client_secret": settings.TRUTH_SOCIAL_WEB_CLIENT_SECRET,
            "grant_type": "password",
            "username": username,
            "password": password,
            "redirect_uri": "urn:ietf:wg:oauth:2.0:oob",
            "scope": "read",
        },
        impersonate="chrome",
    )
    if r is not None and r.status_code != 200:
        click.secho(f"Token exchange failed: {r.status_code} {r.text[:300]}", fg="red")
        if "security_code_required" in r.text:
            click.echo("Run: python -m src.cli ts-login")
        sys.exit(1)
    token = saved or r.json()["access_token"]
    click.secho(f"  Bearer token acquired ({len(token)} characters)", fg="green")

    # Step 3: fetch /context for the target post, authenticated
    # Match truthbrush's exact request shape: chrome136 impersonation +
    # explicit User-Agent header. Cloudflare is pickier on /context than
    # on the timeline endpoints.
    auth_headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 12_2_1) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/136.0.0.0 Safari/537.36",
    }
    # Truth Social extends the standard Mastodon API with a paginated
    # /context/descendants endpoint (the standard /context is blocked by
    # Cloudflare). truthbrush uses this with Link-header pagination.
    click.echo(f"\nFetching /context/descendants for post {post_id}...")
    descendants = []
    next_url = f"{ts_base}{settings.TS_DESCENDANTS_PATH.format(id=post_id)}"
    page = 0
    while next_url:
        r = cffi_requests.get(
            next_url,
            params={"sort": "oldest"} if page == 0 else None,
            headers=auth_headers,
            impersonate="chrome136",
        )
        click.echo(f"  Page {page}: HTTP {r.status_code}")
        if r.status_code != 200:
            click.secho(f"  Failed: {r.text[:300]}", fg="red")
            if page == 0:
                sys.exit(1)
            break

        batch = r.json()
        if not batch:
            break
        descendants.extend(batch)
        click.echo(f"    +{len(batch)} replies (total: {len(descendants)})")

        # Follow Link: <url>; rel="next" pagination
        next_url = None
        link_header = r.headers.get("Link", "")
        for link in link_header.split(","):
            parts = link.split(";")
            if len(parts) == 2 and parts[1].strip() == 'rel="next"':
                next_url = parts[0].strip().strip("<>")
                break

        page += 1
        # Safety cap for the probe — don't paginate forever
        if page >= 3:
            click.echo("  (stopping after 3 pages for the probe)")
            break

    click.secho(f"  Total descendants fetched: {len(descendants)}", fg="green")

    # Step 4: compare to the reported replies_count
    r2 = cffi_requests.get(
        f"{api_base}/statuses/{post_id}",
        headers=auth_headers,
        impersonate="chrome136",
    )
    if r2.status_code == 200:
        reported = r2.json().get("replies_count", "?")
        pct = (len(descendants) / reported * 100) if isinstance(reported, int) and reported else 0
        click.echo(f"  Post's replies_count metric: {reported}")
        click.echo(f"  Coverage: {pct:.1f}%")
        if isinstance(reported, int) and len(descendants) < reported * 0.5:
            click.secho(
                "  ⚠ Likely truncated — /context is capping the response.",
                fg="yellow",
            )
        elif len(descendants) > 0:
            click.secho("  ✓ Looks good — reply tree is intact or nearly so.", fg="green")

    # Step 5: show a sample reply
    if descendants:
        sample = descendants[0]
        acct = sample.get("account", {})
        click.echo("\n  Sample reply:")
        click.echo(f"    @{acct.get('username', '?')} ({acct.get('display_name', '')})")
        from src.collectors.truthsocial_collector import _strip_html
        click.echo(f"    {_strip_html(sample.get('content', ''))[:200]}")

    click.echo("\nDone. Token works, /context returns data.")
    click.echo("Next: wire this token into the collector for full reply fetching.")


# ── collect-truth ───────────────────────────────────────────────────

@main.command("collect-truth")
@click.option("--force", is_flag=True, help="Re-fetch the whole window and merge it into the cache by id")
@click.option("--since", "since_s", default=None,
              help="Override start date (ISO, e.g. 2026-01-01). "
                   "Defaults to settings.COLLECTION_START.")
@click.option("--until", "until_s", default=None,
              help="Override end date (ISO). Defaults to settings.COLLECTION_END.")
@click.option("--handle", default=None,
              help="Only collect this one handle (e.g. realDonaldTrump)")
@click.option("--anonymous", is_flag=True,
              help="Force the paced public API for incremental refresh (no login)")
def collect_truth_cmd(force: bool, since_s: str | None, until_s: str | None,
                      handle: str | None, anonymous: bool):
    """Collect Truth Social posts for the configured accounts. Where a --force
    re-read changes a cached post's text, its labels move to *_superseded
    and its feed row loses its score first, as in ts-fill-text (refused
    while score-posts writes the feed)."""
    from datetime import date as _date
    from src.analysis.stance_local import ScoringInProgress
    from src.collectors.truthsocial_collector import collect_all, collect_user

    start = _date.fromisoformat(since_s) if since_s else settings.COLLECTION_START
    end = _date.fromisoformat(until_s) if until_s else settings.COLLECTION_END

    # Heads-up: the `armada` tracked post (Jan 28 2026) sits outside the
    # default Feb 1 window — pass --since 2026-01-01 to capture it.
    click.echo(f"Window: {start} → {end}")
    click.echo("Truth Social API is free — no budget estimate.\n")

    if handle:
        # Find which tier this handle belongs to
        tier = next(
            (t for t, hs in TRUTH_SOCIAL_ACCOUNTS.items() if handle in hs),
            "admin",
        )
        try:
            posts = collect_user(handle, tier, start=start, end=end, force=force,
                                 use_auth=False if anonymous else None)
        except ScoringInProgress as e:  # score-posts is writing the feed
            click.secho(str(e), fg="red")
            raise SystemExit(1) from None
        click.echo(f"@{handle} [{tier}]: {len(posts)} posts")
        return

    if anonymous:
        from config import settings as _s
        _s.TS_PREFER_AUTH = False
    try:
        summary = collect_all(TRUTH_SOCIAL_ACCOUNTS, start=start, end=end, force=force)
    except ScoringInProgress as e:  # score-posts is writing the feed: the run stops there
        click.secho(str(e), fg="red")
        raise SystemExit(1) from None
    total = sum(summary.values())
    click.echo(f"\nCollected {total} total posts across {len(summary)} accounts:")
    for h, count in sorted(summary.items(), key=lambda x: -x[1]):
        click.echo(f"  @{h}: {count}")


# ── ts-fill-text ────────────────────────────────────────────────────

@main.command("ts-fill-text")
@click.option("--handle", default="realDonaldTrump", show_default=True,
              help="Truth Social account whose cache to fill (not a replies_<slug> cache)")
@click.option("--estimate", is_flag=True,
              help="Count the posts to read and the time at the pacing, then exit (no request)")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="Pilot: read only N of the posts still to read, spread over the window")
def ts_fill_text_cmd(handle: str, estimate: bool, limit: int | None):
    """Re-read by id the cached Truth Social posts with no words of their own
    (no text, or only the quote fallback "RT: <link>"; anonymous, free,
    paced) and put what they carry in the raw cache: a quote post with no
    text of its own takes the quoted text as "RT @acct: ...", like a
    ReTruth, one that quotes a post with no text is stored with no text, and
    every post read gains quote_of / reblog_of / media. Each answer is
    journalled before the cache is touched, so a killed run resumes without
    reading a post twice; with nothing left to read a run only applies the
    journal. Where a post's text changes, its topic and Trump-check labels
    move to *_superseded and its feed row loses its score, so `score-posts`
    and `topic-label` redo exactly those posts. Not alongside collect-truth
    on the same handle."""
    from src.collectors import ts_fill_text as tf

    try:
        p = tf.plan(handle, limit)
    except ValueError as e:
        click.secho(str(e), fg="red")
        raise SystemExit(1) from None
    if not p["cached"]:
        click.secho(f"No cached posts for @{handle} ({tf.cache_path(handle)}).", fg="red")
        raise SystemExit(1)
    click.echo(f"@{handle}: {p['cached']} cached posts, {p['no_text']} with no words of their own "
               f"({p['quote_fallback']} of them only a quote fallback \"RT: <link>\"), "
               f"{p['answered']} of those already read (journal {tf.journal_path().name})")
    click.echo(f"This run: {p['reads']} reads, ≈ {p['est_minutes']:.0f} min at TS_PAGE_DELAY_S "
               f"{settings.TS_PAGE_DELAY_S} s + ~{settings.TS_FILL_EST_REQUEST_S} s a request "
               f"(longer if Truth Social answers 429). Anonymous Truth Social API, free.")
    if estimate:
        return

    def kinds(c) -> str:
        return ", ".join(f"{k} {c.get(k, 0)}" for k in tf.KINDS)

    stopped = None
    if p["reads"]:
        r = tf.fetch(handle, p["todo"])
        stopped = r["stopped"]
        click.echo(f"\nRead {r['requests']}: {kinds(r['kinds'])}")
        if stopped:
            click.secho(f"Stopped early: {stopped}. Rerun to resume from the journal.", fg="red")
    from src.analysis.stance_local import ScoringInProgress

    try:
        a = tf.apply(handle)
    except ScoringInProgress as e:  # score-posts is writing the feed; the journal is kept
        click.secho(f"{e}; the journal is kept, rerun to apply it.", fg="red")
        raise SystemExit(1) from None
    click.echo(f"\nJournal for @{handle}: {kinds(a['kinds'])}")
    click.echo(f"Applied: {a['changed']} records rewritten, {a['text_gained']} of them gained "
               f"text and {a['text_dropped']} lost a bare quote fallback "
               f"({a['already_applied']} were already in; {a['with_text']} read posts carry "
               f"text in all)")
    if a["quotes"]:
        click.echo(f"Quote posts read: {a['quotes']} ({a['quotes_with_text']} carry the quoted "
                   f"text); {a['quotes_of_own']} quote a post in this cache "
                   f"({a['quotes_of_own_with_text']} of them with text, which counts twice)")
    if a["labels_moved"] or a["feed_rows_cleared"]:
        click.echo(f"Made from the old text: labels moved to *_superseded {a['labels_moved']}; "
                   f"{a['feed_rows_cleared']} feed rows cleared ({a['feed_rows_archived']} "
                   f"archived)")
    if a["drifted"]:
        click.secho(f"{len(a['drifted'])} cached posts changed since they were read; left alone.",
                    fg="yellow")
    if a["text_gained"] or a["text_dropped"]:
        click.echo(tf.next_steps(a["labels_moved"]))
    if stopped:
        raise SystemExit(1)


# ── collect-replies ─────────────────────────────────────────────────

@main.command("collect-replies")
@click.option("--force", is_flag=True, help="Ignore cached reply files and re-fetch")
@click.option("--slug", default=None, help="Only collect replies for this tracked-post slug")
def collect_replies_cmd(force: bool, slug: str | None):
    """Fetch Truth Social replies for the posts in config/tracked_posts.py."""
    from config.tracked_posts import TRACKED_POSTS, resolve_post_ids
    from src.collectors.truthsocial_collector import collect_replies, RAW_DIR

    tracked = [tp for tp in TRACKED_POSTS if slug is None or tp.slug == slug]
    if not tracked:
        click.secho(f"No tracked posts match slug={slug!r}", fg="red")
        sys.exit(1)

    ids = resolve_post_ids(tracked)

    total = 0
    for tp in tracked:
        post_id = ids.get(tp.slug)
        if not post_id:
            click.secho(
                f"  ✗ {tp.slug}: no post_id (run `collect` first or pin post_id "
                f"in config/tracked_posts.py)",
                fg="yellow",
            )
            continue

        cache = RAW_DIR / f"replies_{tp.slug}.jsonl"
        if cache.exists() and not force:
            n = sum(1 for _ in open(cache))
            click.secho(f"  ⤷ {tp.slug}: cached ({n} replies) — skip", fg="cyan")
            total += n
            continue

        click.echo(f"  → {tp.slug}: fetching replies to post {post_id}")
        replies = collect_replies(post_id, label=tp.slug)
        click.secho(f"    {len(replies)} replies saved", fg="green")
        total += len(replies)

    click.echo(f"\nTotal replies across {len(tracked)} tracked posts: {total}")


# ── analyze ─────────────────────────────────────────────────────────

@main.command()
@click.option("--llm", is_flag=True, help="Also run Claude LLM scoring (slow, costs tokens)")
@click.option("--no-transformer", is_flag=True, help="Skip the RoBERTa phase")
@click.option("--llm-tiers", default=None,
              help="Comma-separated tiers to LLM-score (e.g. "
                   "'religious_authority,opposition'). Only used with --llm.")
@click.option("--llm-accounts", default=None,
              help="Comma-separated handles to LLM-score. Only used with --llm.")
def analyze(llm: bool, no_transformer: bool,
            llm_tiers: str | None, llm_accounts: str | None):
    """Run sentiment scoring on all cached X data."""
    from src.collectors.x_collector import load_all_cached
    from src.analysis.sentiment import analyze as run_analyze, save

    posts = load_all_cached()
    click.echo(f"Loaded {len(posts)} cached tweets")
    if not posts:
        click.secho("No cached data — run `collect` first.", fg="yellow")
        return

    tiers_list = [t.strip() for t in llm_tiers.split(",")] if llm_tiers else None
    accounts_list = [a.strip() for a in llm_accounts.split(",")] if llm_accounts else None

    df = run_analyze(
        posts,
        use_vader=True,
        use_transformer=not no_transformer,
        use_llm=llm,
        llm_tiers=tiers_list,
        llm_accounts=accounts_list,
    )
    out = save(df)
    click.secho(f"✓ Scored {len(df)} tweets → {out}", fg="green")


# ── visualize ───────────────────────────────────────────────────────

@main.command()
def visualize():
    """Generate all figures from the scored parquet."""
    from src.analysis.sentiment import load_scored
    from src.visualization.plots import generate_all

    if not settings.SENTIMENT_OUTPUT.exists():
        click.secho(f"No scored data at {settings.SENTIMENT_OUTPUT} — run `analyze` first.",
                    fg="yellow")
        return

    df = load_scored()
    click.echo(f"Loaded {len(df)} scored tweets")
    written = generate_all(df)
    click.secho(f"✓ Generated {len(written)} figures in {settings.FIGURES_DIR}", fg="green")
    for p in written:
        click.echo(f"  {p.name}")


# ── summary ─────────────────────────────────────────────────────────

@main.command()
@click.option("--score", default=settings.STANCE_SCORE_COL, show_default=True, help="Score column to summarize")
def summary(score: str):
    """Print stats tables: by account, by tier, weekly trend."""
    from src.analysis.sentiment import load_scored

    if not settings.SENTIMENT_OUTPUT.exists():
        click.secho("No scored data — run `analyze` first.", fg="yellow")
        return

    df = load_scored()
    click.echo(f"\n{'='*60}")
    click.echo(f"RESULTS SUMMARY ({len(df)} tweets, {score})")
    click.echo(f"{'='*60}")

    click.echo("\n--- By account ---")
    stats = df.groupby("user")[score].agg(["mean", "count"]).sort_values("mean")
    for user, row in stats.iterrows():
        bar = "█" * int(abs(row["mean"]) * 20)
        direction = "+" if row["mean"] >= 0 else "-"
        click.echo(f"  @{user:22s}  {row['mean']:+.3f}  n={int(row['count']):4d}  {direction}{bar}")

    click.echo("\n--- By tier ---")
    stats = df.groupby("tier")[score].agg(["mean", "count"]).sort_values("mean")
    for tier, row in stats.iterrows():
        click.echo(f"  {tier:15s}  {row['mean']:+.3f}  n={int(row['count'])}")

    click.echo("\n--- Weekly trend ---")
    df = df.copy()
    df["week"] = df["created_at"].dt.isocalendar().week.astype(int)
    weekly = df.groupby("week")[score].mean()
    for week, val in weekly.items():
        bar = "█" * int(abs(val) * 30)
        direction = "+" if val >= 0 else "-"
        click.echo(f"  Week {week:2d}: {val:+.3f}  {direction}{bar}")


# ── event-study ─────────────────────────────────────────────────────

@main.command("event-study")
@click.option("--slug", default=None, help="Drill into a single tracked-post slug")
@click.option("--window-hours", default=48, show_default=True,
              help="Pre/post window for broadcaster event comparison")
@click.option("--score", default=None,
              help="Force a score column (default: best available)")
@click.option("--broadcaster/--no-broadcaster", default=True,
              help="Also run the pre/post timeline-event comparison on broadcaster data")
@click.option("--force-score", is_flag=True,
              help="Re-run sentiment on replies even if reply_sentiment.parquet exists")
def event_study_cmd(slug: str | None, window_hours: int, score: str | None,
                    broadcaster: bool, force_score: bool):
    """Run the per-post reply and broadcaster event-window analyses."""
    from src.analysis.event_study import (
        load_or_score_replies,
        summarize_post_replies,
        summarize_all_posts,
        segment_by_loyalty,
        compare_events,
    )

    # 1. Reply-level (audience sentiment on tracked posts)
    df_replies = load_or_score_replies(force=force_score)
    if df_replies.empty:
        click.secho("No reply data — run `collect-replies` first.", fg="yellow")
    else:
        click.echo(f"\n{'='*70}")
        click.echo(f"REPLY SENTIMENT ({len(df_replies)} replies across tracked posts)")
        click.echo(f"{'='*70}")

        if slug:
            summaries = pd.DataFrame(
                [summarize_post_replies(df_replies, slug, score_col=score).as_row()]
            )
        else:
            summaries = summarize_all_posts(df_replies, score_col=score)

        if summaries.empty:
            click.secho("(no matching replies)", fg="yellow")
        else:
            click.echo(
                f"\n{'slug':20s} {'N':>6s}  {'mean':>8s}  {'95% CI':>18s}  "
                f"{'crit%':>6s} {'neut%':>6s} {'supp%':>6s}"
            )
            click.echo("-" * 78)
            for _, row in summaries.iterrows():
                ci = f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
                click.echo(
                    f"{row['slug']:20s} {int(row['n']):>6d}  "
                    f"{row['mean_score']:+8.3f}  {ci:>18s}  "
                    f"{row['pct_critical']:>5.1f}% {row['pct_neutral']:>5.1f}% "
                    f"{row['pct_supportive']:>5.1f}%"
                )
            click.echo(f"\nscore col: {summaries.iloc[0]['score_col']}   "
                       f"label col: {summaries.iloc[0]['label_col']}")

        # Loyalty segmentation — the within-MAGA civil-war test
        click.echo("\n--- Loyalty-tier segmentation ---")
        loyalty = segment_by_loyalty(df_replies, score_col=score)
        if loyalty.empty:
            click.secho("(no loyalty data)", fg="yellow")
        else:
            for _, row in loyalty.iterrows():
                slug_col = row.get("tracked_slug", "(all)")
                ci = f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
                click.echo(
                    f"  {str(slug_col):20s}  {row['loyalty_tier']:7s}  "
                    f"n={int(row['n']):4d}  {row['mean']:+.3f}  {ci}"
                )

    # 2. Broadcaster-level (pre/post around timeline events)
    if broadcaster:
        if not settings.SENTIMENT_OUTPUT.exists():
            click.secho(
                f"\nNo broadcaster sentiment at {settings.SENTIMENT_OUTPUT} — "
                f"run `analyze` first.", fg="yellow"
            )
            return

        from config.timeline import ANALYSIS_END, ANALYSIS_START, EVENTS
        from src.analysis.sentiment import load_scored

        df_bcast = load_scored()
        day = pd.to_datetime(df_bcast["created_at"], utc=True).dt.date
        n_in = int(((day >= ANALYSIS_START) & (day <= ANALYSIS_END)).sum())
        click.echo(f"\n{'='*70}")
        click.echo(
            f"BROADCASTER EVENT WINDOWS (±{window_hours}h on {n_in} posts, "
            f"{ANALYSIS_START} to {ANALYSIS_END} UTC)"
        )
        click.echo(f"{'='*70}")

        results = compare_events(
            df_bcast,
            EVENTS,
            window_hours=window_hours,
            score_col=score,
            start=ANALYSIS_START,
            end=ANALYSIS_END,
        )
        if results.empty:
            click.secho("(no events had any data in window)", fg="yellow")
            return

        click.echo(
            f"\n{'date':10s}  {'event':36s}  {'n_pre':>5s} {'n_post':>6s}  "
            f"{'pre':>7s} {'post':>7s}  {'Δ [95% CI]':>22s}"
        )
        click.echo("-" * 100)
        for _, row in results.iterrows():
            ci = f"[{row['diff_ci_low']:+.2f}, {row['diff_ci_high']:+.2f}]"
            diff_ci = f"{row['diff']:+.3f} {ci}"
            label = (row["event_label"][:34] + "..") if len(row["event_label"]) > 36 else row["event_label"]
            mark = " *" if row["cut"] else ""
            click.echo(
                f"{row['event_date']:10s}  {label:36s}  "
                f"{int(row['n_pre']):>5d} {int(row['n_post']):>6d}  "
                f"{row['mean_pre']:+7.3f} {row['mean_post']:+7.3f}  {diff_ci:>22s}{mark}"
            )
        if results["cut"].any():
            click.echo(
                f"\n* window runs past {ANALYSIS_START} to {ANALYSIS_END} (ANALYSIS_START / "
                "ANALYSIS_END): its pre or post side is short, not a full window"
            )
        click.echo(f"\nscore col: {results.iloc[0]['score_col']}")


# ── stance ─────────────────────────────────────────────────────────

@main.command()
@click.option("--n", "n_per_bucket", default=50, show_default=True,
              help="Replies to sample per sentiment bucket per post")
@click.option("--force", is_flag=True, help="Re-score even if cached")
@click.option("--model", default=None,
              help="Override LLM model (default: settings.LLM_MODEL)")
def stance(n_per_bucket: int, force: bool, model: str | None):
    """Run LLM stance classification on a stratified reply sample."""
    from src.analysis.event_study import (
        load_or_score_replies,
        stratified_stance_sample,
        score_stance,
        stance_summary,
    )

    df_replies = load_or_score_replies()
    if df_replies.empty:
        click.secho("No reply data — run `collect-replies` then `event-study` first.",
                     fg="yellow")
        return

    sample = stratified_stance_sample(df_replies, n_per_bucket=n_per_bucket)
    click.echo(f"Stratified sample: {len(sample)} replies "
               f"({n_per_bucket}/bucket × 3 buckets × "
               f"{sample['tracked_slug'].nunique()} posts + flippers)")

    kwargs = {"force": force}
    if model:
        kwargs["model"] = model

    result = score_stance(sample, **kwargs)
    # Freeze new posts' random draws, drawn from this same frame, now that
    # they are saved: a later reply collection can't move what
    # reply-population weights (it records only draws stance_sample holds).
    from src.analysis.event_study import pick_score_col
    from src.analysis.inference import reply_draws
    reply_draws(df_replies, n_per_bucket=n_per_bucket, score_col=pick_score_col(df_replies))
    stance_summary(result)


# ── stance-model experiments (GPU Jobs; see k8s/README.md) ────────

def _load_scored_frame():
    import pandas as pd
    if not settings.SENTIMENT_OUTPUT.exists():
        click.secho(f"No {settings.SENTIMENT_OUTPUT} -- run analyze --llm first", fg="red")
        sys.exit(1)
    return pd.read_parquet(settings.SENTIMENT_OUTPUT)


def _fmt_estimate(est: dict) -> str:
    cache = ""
    if est.get("cached_prefix_calls"):
        cache = (f"; ≈ ${est['usd']:.2f} with the shared prefix cached on "
                 f"{est['cached_prefix_calls']} calls (optimistic: in the v2 pilot the cache "
                 f"engaged for 1 parent post in 8)")
    return (f"{est['calls']} calls to {est.get('model', settings.TEACHER_CHECK_MODEL)}: "
            f"~{est['input_tokens']:,} input + ~{est['output_tokens']:,} output tokens "
            f"≈ ${est['usd_no_cache']:.2f} at direct-API prices{cache} "
            f"(${est['price_in_per_mtok']:g} / ${est['price_out_per_mtok']:g} per MTok; input "
            f"tokens = characters / {settings.TEACHER_EST_CHARS_PER_TOKEN:g}; no API call)")


def _confirm_paid(n_calls: int, yes: bool) -> bool:
    """True to go ahead: nothing to pay for, --yes, or the user says so."""
    if n_calls == 0 or yes:
        return True
    if click.confirm("Run?", default=False):
        return True
    click.echo("Aborted.")
    return False


def _refuse_over_cap(todo: int, cap: int, fix: str) -> None:
    """Exit before the prompt when run_labels would refuse the run anyway, so
    a 'yes' is not answered with a traceback."""
    if todo > cap:
        click.secho(f"{todo} calls is over the cap ({cap}): {fix}", fg="red")
        sys.exit(1)


@main.command("teacher-check")
@click.option("--source", type=click.Choice(["x", "trump"]), default="x", show_default=True,
              help="x: Haiku vs the teacher on X posts; trump: the distilled scorer vs the "
                   "teacher on Trump's Truth Social feed")
@click.option("--n", type=int, default=None,
              help=f"Posts to label (default {settings.TEACHER_CHECK_N} for x, spread across "
                   f"tiers; {settings.TRUMP_TEACHER_CHECK_N} for trump)")
@click.option(
    "--all",
    "whole_feed",
    is_flag=True,
    help="(trump) Every post of his feed with text, not a sample: the labels "
    "already made are reused; then --merge puts them on the feed as score_opus",
)
@click.option(
    "--merge",
    is_flag=True,
    help="(trump) Write the cached labels onto the feed parquet by id as "
    "score_<tag> / label_<tag> (score_opus for claude-opus-5); no API call",
)
@click.option("--model", default=settings.TEACHER_CHECK_MODEL, show_default=True)
@click.option("--estimate", is_flag=True, help="Count and price the calls; no API call")
@click.option("--yes", is_flag=True,
              help="(trump) Run without the confirmation prompt; the x check never asks")
@click.option("--batch", type=click.Choice(["submit", "status", "collect"]), default=None,
              help="(trump) Through the Message Batches API at half price: submit the posts still "
                   "to label, poll, then collect into the same labels and report")
@click.option("--results-file", type=click.Path(exists=True), default=None,
              help="(--batch collect) Read a downloaded results JSONL instead of streaming it")
@click.option("--report", is_flag=True,
              help="(trump) Rebuild the report from the cached labels; no API call")
def teacher_check_cmd(source: str, n: int | None, whole_feed: bool, merge: bool, model: str,
                      estimate: bool, yes: bool, batch: str | None, results_file: str | None,
                      report: bool):
    """Relabel a sample with a stronger Claude model and report disagreement:
    with the Haiku labels on X posts (per tier + worst cases), or with the
    distilled scorer on Trump's own feed (by phase, war posts). API only.
    The Trump check runs direct or, with --batch, at batch prices; --all
    takes his whole feed, and --merge writes its labels onto the feed."""
    from src.analysis import stance_local as sl
    if source == "trump":
        _check_batch_flags(batch, results_file, report, estimate=estimate)
        if whole_feed and n is not None:
            raise click.UsageError("--all and --n: the whole feed, or a sample of n")
        if merge and (batch or estimate or report or whole_feed or n is not None):
            raise click.UsageError("--merge runs on its own: it writes the cached labels")
        if merge:
            _trump_merge(model)
            return
        _trump_check(
            None if whole_feed else n or settings.TRUMP_TEACHER_CHECK_N,
            model,
            estimate,
            yes,
            batch,
            results_file,
            report,
        )
        return
    if batch or results_file or report or whole_feed or merge:
        raise click.UsageError(
            "--batch, --results-file, --report, --all and --merge go with --source trump"
        )
    from src.analysis.sentiment import llm_prompt
    n = n or settings.TEACHER_CHECK_N
    df = _load_scored_frame()
    sample, cached, todo = sl.teacher_check_todo(df, n=n, model=model)
    est = sl.estimate_direct_cost([llm_prompt(t, u) for t, u in zip(todo["text"], todo["user"])],
                                  model=model)
    click.echo(f"{len(sample)} sampled, {len(cached)} cached; {_fmt_estimate({**est, 'model': model})}")
    # No prompt: the k8s teacher-check Job runs this with no stdin, and
    # starting that Job is the approval (AGENTS.md, paid runs).
    if estimate:
        return
    joined = sl.teacher_check(df, n=n, model=model)
    rep = sl.teacher_report(joined, model)
    click.echo(f"\nHaiku vs {model} on {len(joined)} posts (ref = Haiku score_llm):")
    click.echo(f"{'tier':22s}{'n':>6s}{'pearson':>9s}{'mae':>7s}{'sign agr':>10s}{'flips':>7s}")
    for r in rep["by_tier"]:
        click.echo(f"{r['tier']:22s}{r['n']:>6d}{r['pearson']:>9.3f}{r['mae']:>7.3f}"
                   f"{r['sign_agreement']:>10.1%}{r['sign_flip_rate']:>7.1%}")
    click.echo("\nLargest disagreements:")
    for w in rep["worst"][:10]:
        click.echo(f"  [{w['tier']}] @{w['user']} haiku={w['score_llm']:+.2f} "
                   f"{model.split('-')[1]}={w['score_teacher']:+.2f} | {w['text']}")


def _agreement_row(name: str, r: dict) -> str:
    return (f"{name:24s}{r['n']:>5d}{r['pearson']:>9.3f}{r['mae']:>7.3f}{r['sign_flip_rate']:>7.1%}"
            f"{r['mean_teacher']:>+9.3f}{r['mean_model']:>+9.3f}{r['mean_diff']:>+9.3f}")


def _check_batch_flags(batch: str | None, results_file: str | None, report: bool, *,
                       estimate: bool, limit: int | None = None) -> None:
    """Reject flag mixes that would be silently ignored."""
    if report and (batch or estimate or limit):
        raise click.UsageError("--report runs on its own: it rebuilds the report from the cache")
    if batch in ("status", "collect") and (estimate or limit):
        raise click.UsageError(f"--estimate and --limit go with --batch submit, "
                               f"not --batch {batch}")
    if results_file and batch != "collect":
        raise click.UsageError("--results-file goes with --batch collect")


def _fmt_batch_estimate(est: dict) -> str:
    """The token estimate's ceiling at batch prices. No cached-prefix figure:
    the pilot showed it low, and caching in a batch is best-effort."""
    return (f"at batch prices ({est['batch_discount']:g} x direct): "
            f"≈ ${est['usd_batch_no_cache']:.2f} with no cache hits (the ceiling); no API call")


def _fmt_pilot_estimate(est: dict, batch: bool) -> str:
    """The run priced at what the 2026-10-04 v2 pilot was really billed."""
    p = settings.TEACHER_V2_PILOT
    at = (f"≈ ${est['usd_pilot_batch']:.2f} at batch prices (≈ ${est['usd_pilot']:.2f} direct)"
          if batch else f"≈ ${est['usd_pilot']:.2f} direct")
    return (f"pilot-calibrated: {at}, at the rates the {p['calls']}-call v2 pilot was billed on "
            f"2026-10-04 (${est['pilot_usd_per_call']:.4f} a call direct on prompts averaging "
            f"{p['prompt_chars'] / p['calls']:,.0f} characters; here input scales with "
            f"{est['prompt_chars']:,} prompt characters, output is "
            f"{p['output_tokens'] / p['calls']:.0f} tokens a call)")


def _refuse_open_batch(check: str, doing: str) -> None:
    """Exit before the prompt while the check's last batch is not collected."""
    from src.analysis import stance_local as sl
    st = sl.open_batch(check)
    if st:
        click.secho(sl.open_batch_message(check, st, doing), fg="red")
        sys.exit(1)


def _batch_poll(
    check: str,
    action: str,
    results_file: str | None,
    show,
    keep_batch: bool = False,
    again: str = "--batch collect",
) -> None:
    """--batch status / collect for a check; `show(report, state)` prints the
    report a collect writes; `again` is the command that collects it again."""
    from pathlib import Path as _P

    from src.analysis import stance_local as sl

    try:
        if action == "status":
            st, rep = sl.teacher_batch_status(check), None
        else:
            st, rep = sl.teacher_batch_collect(
                check,
                results_file=_P(results_file) if results_file else None,
                keep_batch=keep_batch,
            )
    except FileNotFoundError as e:
        click.secho(str(e), fg="yellow")
        sys.exit(1)
    except RuntimeError as e:  # a submit that never recorded its batch id
        click.secho(str(e), fg="red")
        sys.exit(1)
    click.echo(f"batch {st['batch_id']}: {st['status']}  {st.get('collected') or st.get('counts')}")
    if st.get("spend"):
        s = st["spend"]
        click.echo(
            f"billed: {s['input_tokens']:,} input, "
            f"{s['cache_creation_input_tokens']:,} cache-write, "
            f"{s['cache_read_input_tokens']:,} cache-read, {s['output_tokens']:,} output "
            f"tokens ≈ ${s['usd_batch']:.2f} at batch prices "
            f"(${s['usd_direct']:.2f} direct)"
        )
        if s.get("calls_without_usage"):
            click.secho(
                f"{s['calls_without_usage']} results carried no usage: the bill above "
                "leaves them out",
                fg="yellow",
            )
        if s.get("output_tokens_per_call") is not None:
            p95 = s.get("output_tokens_p95")
            click.echo(
                f"output {s['output_tokens_per_call']:.1f} tokens a call"
                + (f" (p95 {p95:.0f})" if p95 is not None else "")
                + f"; stop reasons {s.get('stop_reasons')}"
            )
        if (s.get("stop_reasons") or {}).get("max_tokens"):
            click.secho(
                f"{s['stop_reasons']['max_tokens']} answers stopped at max_tokens "
                f"({st.get('max_tokens')}; thinking counts against it): raise it before "
                "the next batch",
                fg="yellow",
            )
    dl = st.get("delete") or {}
    if dl.get("status") == "deleted":
        click.echo(f"batch {st['batch_id']} deleted on the API (its replies are not kept there)")
    elif dl.get("status") == "kept":
        click.echo(
            f"batch {st['batch_id']} kept on the API (--keep-batch): {again} without "
            "--keep-batch, or the next submit, deletes it; else its results stay there "
            "for 29 days"
        )
    elif dl.get("status") == "failed":
        click.secho(
            f"batch {st['batch_id']}: delete failed ({dl.get('error')}); {again} "
            "to retry (the next submit tries too, and refuses while it fails), or "
            "delete it in the Console",
            fg="yellow",
        )
    if st.get("short_read") and st["status"] != "collected":
        sr = st["short_read"]
        click.secho(
            f"short read ({sr['source']}): {sr['missing']} of {st['n_submitted']} "
            f"submitted ids have no result in it, {sr['ignored']['not_submitted']} "
            f"results were for ids not in this batch; {sr['labelled']} labels added. "
            f"The batch stays open: {again} again from the stream or the whole "
            "results file.",
            fg="red",
        )
        sys.exit(1)
    if rep is not None:
        show(rep, st)


def _echo_submitted(st: dict | None, then: str) -> None:
    """The submitted batch, and `then`: the commands that poll and collect it."""
    if st is None:
        click.echo("nothing submitted: every row is labelled")
        return
    click.echo(
        f"batch {st['batch_id']} {st['status']}  ({st['n_submitted']} requests); then: {then}"
    )


def _print_trump_report(rep: dict, model: str) -> None:
    click.echo(f"\n{rep['col']} vs {model} on {rep['n']} Trump posts "
               f"(mean diff = model - teacher; war posts by topic={rep['topic_source']}):")
    click.echo(f"{'':24s}{'n':>5s}{'pearson':>9s}{'mae':>7s}{'flips':>7s}{'teacher':>9s}{'model':>9s}{'diff':>9s}")
    click.echo(_agreement_row("all posts", rep["all"]))
    for r in rep["by_phase"]:
        click.echo(_agreement_row(f"  {r['phase']}", r))
    click.echo(_agreement_row("war posts", rep["war_posts"]))
    for r in rep["war_by_phase"]:
        click.echo(_agreement_row(f"  {r['phase']}", r))


def _trump_merge(model: str) -> None:
    """teacher-check --source trump --merge."""
    from src.analysis import stance_local as sl

    if sl.open_batch("trump"):
        click.secho(
            "a Trump batch is open: its labels are not merged until it is collected", fg="yellow"
        )
    try:
        _, cov = sl.trump_merge(model)
    except (FileNotFoundError, ValueError, RuntimeError) as e:  # RuntimeError: score-posts runs
        click.secho(str(e), fg="red")
        sys.exit(1)
    click.echo(
        f"{cov['column']} on {cov['with_text_labelled']} of {cov['with_text']} feed posts "
        f"with text ({cov['labelled']} of {cov['posts']} rows) -> "
        f"{settings.TRUMP_FEED_STANCE}"
    )
    if cov["stale"]:
        click.secho(
            f"{cov['stale']} labels were made from another text of the post: left out", fg="yellow"
        )
    if cov["with_text_labelled"] < cov["with_text"]:
        click.secho(
            f"{cov['with_text'] - cov['with_text_labelled']} posts with text have no "
            "label: `phases --source trump --score " + cov["column"] + "` leaves them "
            "out (teacher-check --source trump --all labels them)",
            fg="yellow",
        )


def _fmt_fit_estimate(est: dict) -> str:
    """The run priced on the usage the Trump check's own batches were billed."""
    f, fit = est["fit"], settings.POST_PROMPT_TOKEN_FIT["trump"]
    basis = (
        "measured"
        if f["output_measured"]
        else f"{settings.POST_PROMPT_TOKEN_FIT['model']}'s, unmeasured for {est['model']}"
    )
    return (
        f"usage-fit: ≈ ${f['usd_batch']:.2f} at batch prices (≈ ${f['usd_direct']:.2f} "
        f"direct; ceiling ${f['usd_batch_ceiling']:.2f} at the p95 output): "
        f"{fit['tokens_per_char']:g} input tokens a prompt character + "
        f"{fit['fixed_tokens']:g}, {fit['output_tokens']:g} output tokens a call ({basis}), "
        f"fit on the 2026-10-05/06 Trump check batches; no API call"
    )


def _trump_check(n: int | None, model: str, estimate: bool, yes: bool, batch: str | None = None,
                 results_file: str | None = None, report: bool = False) -> None:
    """teacher-check --source trump: direct, or through a batch; n None is
    the whole feed."""
    from src.analysis import stance_local as sl
    if report:
        _print_trump_report(sl.trump_teacher_report(model), model)
        return
    if batch in ("status", "collect"):
        _batch_poll("trump", batch, results_file,
                    lambda rep, st: _print_trump_report(rep, st["model"]),
                    again="teacher-check --source trump --batch collect")
        return
    est = sl.trump_check_estimate(n=n, model=model)
    what = "posts with text (the whole feed)" if n is None else "sampled posts with text"
    click.echo(f"Trump feed: {est['sample']} {what}, {est['cached']} cached, "
               f"cap {est['cap']}; {_fmt_estimate(est)}")
    if batch:
        click.echo(_fmt_batch_estimate(est))
    click.echo(_fmt_pilot_estimate(est, bool(batch)))
    click.echo(_fmt_fit_estimate(est))
    if sl.open_batch("trump"):
        if estimate:
            click.secho("a Trump batch is open: these calls include its requests", fg="yellow")
        else:
            _refuse_open_batch("trump", "a new batch" if batch else "a direct run")
    _refuse_over_cap(est["todo"], est["cap"],
                     "raise TRUMP_TEACHER_CHECK_MAX_CALLS deliberately or lower --n")
    if not est["todo"]:
        click.echo("nothing to label: each of these posts has a label made from its text now")
    if estimate and est["todo"] and n is None:
        click.echo("then: teacher-check --source trump --merge (score_opus on the feed)")
    if estimate or not _confirm_paid(est["todo"], yes):
        return
    if batch == "submit":
        params = {"n": n, "seed": settings.TEACHER_SAMPLE_SEED, "col": "score_opus_distilled"}
        st = sl.teacher_batch_submit("trump", params=params, model=model)
        _echo_submitted(st, "teacher-check --source trump --batch status / collect")
        return
    rep = sl.trump_teacher_check(n=n, model=model)
    _print_trump_report(rep, model)


@main.command("stance-distill")
@click.option("--base-model", default=settings.DISTILL_BASE_MODEL, show_default=True)
@click.option("--epochs", default=settings.DISTILL_EPOCHS, show_default=True)
@click.option("--label-col", default="score_llm", show_default=True,
              help="Teacher column to regress (e.g. score_opus after `relabel merge`)")
@click.option("--recipe", default=None,
              help="Name of a settings.DISTILL_SWEEP recipe; overrides base-model/epochs")
@click.option("--fit-all", is_flag=True,
              help="After the holdout evaluation, refit on all labels -> stance_distilled_final[_<label>]")
@click.option("--with-replies", is_flag=True,
              help="Mix the teacher-labelled reply sample into training (tier=reply_<post>; 20%% held out)")
def stance_distill_cmd(base_model: str, epochs: int, label_col: str, recipe: str | None, fit_all: bool,
                       with_replies: bool):
    """Fine-tune an encoder to reproduce the teacher stance score (GPU)."""
    from src.analysis.stance_local import distill, reply_label_frame
    extra = reply_label_frame(label_col=label_col) if with_replies else None
    m = distill(_load_scored_frame(), base_model=base_model, epochs=epochs, label_col=label_col,
                recipe=recipe, fit_all=fit_all, extra=extra)
    for r in m.get("distilled_by_tier", []):
        if str(r["tier"]).startswith("reply_") or r["tier"] == "ALL":
            click.echo(f"  {r['tier']:26s} n={r['n']:4d} pearson={r['pearson']:.3f} "
                       f"sign_agr={r['sign_agreement']:.1%} flips={r['sign_flip_rate']:.1%}")
    click.echo(f"distilled vs teacher: {m['distilled_vs_teacher']}")
    if "roberta_valence_vs_teacher" in m:
        click.echo(f"RoBERTa valence vs teacher (same rows): {m['roberta_valence_vs_teacher']}")


@main.command("stance-sweep")
@click.option("--folds", default=settings.DISTILL_CV_FOLDS, show_default=True)
@click.option("--label-col", default="score_llm", show_default=True)
def stance_sweep_cmd(folds: int, label_col: str):
    """Run every distillation recipe in settings.DISTILL_SWEEP, cross-validate
    the best, and fit it on all labels (GPU; hours). Resumable."""
    from src.analysis.stance_local import sweep
    s = sweep(_load_scored_frame(), folds=folds, label_col=label_col)
    click.echo(f"{'recipe':16s}{'pearson':>9s}{'mae':>7s}{'sign agr':>10s}{'flips':>7s}")
    for r in s["results"]:
        h = r.get("holdout")
        if h:
            click.echo(f"{r['name']:16s}{h['pearson']:>9.3f}{h['mae']:>7.3f}{h['sign_agreement']:>10.1%}{h['sign_flip_rate']:>7.1%}")
        else:
            click.echo(f"{r['name']:16s}  FAILED: {r.get('error', '')[:60]}")
    click.echo(f"\nbest: {s.get('best')}  cv: {s.get('cv')}")


@main.command("stance-local-llm")
@click.option("--model", default=settings.LOCAL_LLM_MODEL, show_default=True)
@click.option("--n", default=settings.LOCAL_LLM_EVAL_N, show_default=True)
@click.option("--thinking/--no-thinking", default=False, show_default=True,
              help="Enable the model's reasoning mode (Qwen3 enable_thinking)")
@click.option("--max-new-tokens", default=None, type=int,
              help=f"Generation budget (default {settings.LOCAL_LLM_MAX_NEW_TOKENS}; use ~1024 with --thinking)")
@click.option("--batch-size", default=None, type=int,
              help=f"Prompts per generate() call (default {settings.LOCAL_LLM_BATCH}; 2-4 with --thinking "
                   "on a 10 GB GPU, the KV cache scales with batch x max_new_tokens)")
def stance_local_llm_cmd(model: str, n: int, thinking: bool, max_new_tokens: int | None,
                         batch_size: int | None):
    """Score a held-out sample with an open instruct model (GPU) and report
    agreement with the teacher."""
    from src.analysis.stance_local import local_llm_eval
    kw = {"thinking": thinking}
    if max_new_tokens:
        kw["max_new_tokens"] = max_new_tokens
    if batch_size:
        kw["batch_size"] = batch_size
    m = local_llm_eval(_load_scored_frame(), model_name=model, n=n, **kw)
    click.echo(f"unparseable: {m['unparseable_rate']:.1%}")
    click.echo(f"local vs teacher: {m['local_vs_teacher']}")
    if "roberta_valence_vs_teacher" in m:
        click.echo(f"RoBERTa valence vs teacher (same rows): {m['roberta_valence_vs_teacher']}")


@main.command("score-distilled")
@click.option(
    "--model-dir",
    default=None,
    help=f"Model directory (default MODELS_DIR/{settings.DISTILLED_SCORER_DIR}, "
    "the scorer of record)",
)
@click.option(
    "--col", default=settings.DISTILLED_SCORER_COL, show_default=True, help="Output column"
)
@click.option(
    "--max-len",
    type=int,
    default=None,
    help="Token cap at inference (default: the model's training length, recipe.txt)",
)
def score_distilled_cmd(model_dir: str | None, col: str, max_len: int | None):
    """Score every cached reply with a distilled model (population-level stance).
    A column recorded (reply_sentiment_columns.json) or known
    (settings.DISTILLED_COLUMN_MODELS) as another model's is refused."""
    from pathlib import Path as _P
    from src.analysis.stance_local import ScoringRefused, score_replies

    try:
        df = score_replies(_P(model_dir) if model_dir else None, col=col, max_len=max_len)
    except ScoringRefused as e:  # another model's column, a reply model, no model there
        click.secho(str(e), fg="red")
        sys.exit(1)
    click.echo(df.groupby("tracked_slug")[col].agg(["mean", "count"]).round(3).to_string())


@main.command("reply-distill")
@click.option("--lopo", "mode", flag_value="lopo",
              help="Leave-one-post-out evaluation of every variant and seed (resumable)")
@click.option("--fit-all", "mode", flag_value="fit_all",
              help="Fit --variant on every labelled reply "
                   "-> stance_distilled_final_reply_<variant>")
@click.option("--crossfit", "mode", flag_value="crossfit",
              help="Per post, fit --variant on the other posts' labels and score that post's "
                   "replies -> score_<variant>_crossfit (the column reply-population can weight)")
@click.option("--variants", default=",".join(settings.REPLY_DISTILL_VARIANTS), show_default=True,
              help="(--lopo) Comma-separated input variants")
@click.option("--variant", type=click.Choice(list(settings.REPLY_DISTILL_VARIANTS)), default=None,
              help="(--fit-all, --crossfit) Input variant, chosen from the --lopo results")
@click.option("--seeds", type=click.IntRange(min=1), default=settings.REPLY_DISTILL_SEEDS,
              show_default=True, help="(--lopo) Seeds per fold")
@click.option("--seed", type=int, default=settings.DISTILL_SEED, show_default=True,
              help="(--fit-all, --crossfit) Seed")
@click.option("--col", default=None, help="(--crossfit) Output column")
@click.option("--base-dir", default=None,
              help=f"Model to fine-tune (default MODELS_DIR/{settings.REPLY_DISTILL_BASE})")
@click.option("--force", is_flag=True, help="(--lopo) Start over, replacing the results file")
def reply_distill_cmd(mode: str | None, variants: str, variant: str | None, seeds: int, seed: int,
                      col: str | None, base_dir: str | None, force: bool):
    """Fine-tune the posts-only stance model on the Opus reply labels, the reply
    alone ("text") or with the post it answers ("ctx") (GPU)."""
    from pathlib import Path as _P

    from src.analysis import stance_local as sl
    if mode is None:
        raise click.UsageError("pick one of --lopo, --fit-all, --crossfit")
    if mode != "lopo" and variant is None:
        raise click.UsageError("--fit-all and --crossfit need --variant")
    base = _P(base_dir) if base_dir else None
    if mode == "lopo":
        vs = tuple(v.strip() for v in variants.split(",") if v.strip())
        bad = sorted(set(vs) - set(settings.REPLY_DISTILL_VARIANTS))
        if bad or not vs:
            raise click.UsageError(f"--variants: one or more of {settings.REPLY_DISTILL_VARIANTS}")
        res = sl.reply_lopo(variants=vs, seeds=seeds, base_dir=base, force=force)
        click.echo(f"{'model':6s}{'post':20s}{'n':>6s}{'seeds':>6s}{'pearson':>16s}{'mae':>7s}"
                   f"{'sign agr':>10s}{'flips':>7s}")
        for r in res["summary"]:
            spread = (f" [{r['pearson_min']:.2f},{r['pearson_max']:.2f}]"
                      if r["model"] != "base" else "")
            click.echo(f"{r['model']:6s}{r['post']:20s}{r['n']:>6d}{r['seeds']:>6d}"
                       f"{r['pearson']:>7.3f}{spread:>9s}{r['mae']:>7.3f}"
                       f"{r['sign_agreement']:>10.1%}{r['sign_flip_rate']:>7.1%}")
        return
    if mode == "fit_all":
        meta = sl.reply_fit_all(variant, seed=seed, base_dir=base)
        click.echo(f"{meta['recipe']}: {meta['n_rows']} replies ({meta['label_version']} labels), "
                   f"seed {meta['seed']}, max_len {meta['max_len']}, from {meta['base_model_dir']}")
        return
    rep = sl.reply_crossfit(variant, seed=seed, col=col, base_dir=base)
    click.echo(f"{rep['col']}: {rep['variant']} at max_len {rep['max_len']}, seed {rep['seed']}")
    for post, r in rep["posts"].items():
        h, b = r["held_out"], r["base_held_out"]
        click.echo(f"  {post:20s} scored {r['n_scored']:>6d}  held-out n={h['n']:4d} "
                   f"pearson {h['pearson']:.3f} (published {b['pearson']:.3f})")


@main.command("score-replies-ctx")
@click.option("--model-dir", required=True, help="A reply-distill --fit-all model dir")
@click.option("--col", required=True, help="Output column (e.g. score_ctx_distilled)")
@click.option("--batch-size", default=settings.REPLY_SCORE_BATCH, show_default=True)
def score_replies_ctx_cmd(model_dir: str, col: str, batch_size: int):
    """Score every reply with text with a reply-domain model, at its training
    input (with the parent post for ctx) and length (GPU). Not for
    reply-population: the model saw the labelled sample (use --crossfit)."""
    from pathlib import Path as _P

    from src.analysis.stance_local import score_replies_with
    df = score_replies_with(_P(model_dir), col, batch_size)
    click.echo(df.groupby("tracked_slug")[col].agg(["mean", "count"]).round(3).to_string())


# ── relabel (Opus teacher via the Batch API) ──────────────────────

@main.command("relabel")
@click.argument("action", type=click.Choice(["estimate", "submit", "status", "collect", "merge", "resubmit"]))
@click.option("--model", default=settings.TEACHER_CHECK_MODEL, show_default=True)
@click.option("--yes", is_flag=True, help="Submit without the confirmation prompt")
@click.option("--results-file", type=click.Path(exists=True), default=None,
              help="collect: read a downloaded results JSONL instead of the SDK stream "
                   "(curl the batch's results_url)")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="estimate/submit/resubmit: only the first N posts by id (a larger set goes "
                   "in parts under RELABEL_MAX_CALLS / RELABEL_MAX_USD)")
def relabel_cmd(action: str, model: str, yes: bool, results_file: str | None,
                limit: int | None):
    """Relabel every labelled post with a stronger teacher through the Batch
    API (half price, ~1 h). Steps: estimate -> submit -> status -> collect
    -> merge; `resubmit` retries the ids that failed in the last collect.
    Each submit and resubmit is capped (RELABEL_MAX_CALLS, RELABEL_MAX_USD
    against the estimate's ceiling)."""
    from src.analysis import relabel as rl
    if limit is not None and action not in ("estimate", "submit", "resubmit"):
        raise click.UsageError("--limit goes with estimate, submit or resubmit")
    if action in ("estimate", "submit", "resubmit"):
        try:
            rl.refuse_model(model)  # another model is a second rater: post-label --job rater
        except ValueError as e:
            click.secho(str(e), fg="red")
            sys.exit(1)
    if action in ("estimate", "submit", "resubmit", "merge"):
        df = _load_scored_frame()
    if action == "estimate":
        todo = rl.posts_to_label(df, model)
        est = rl.estimate(rl.first_by_id(todo, limit), model)
        part = f" (the first {est['calls']:,} of {len(todo):,} by id)" if limit else ""
        click.echo(f"{rl.estimate_line(est)}{part}; columns score_{rl.tag_for(model)} / "
                   f"label_{rl.tag_for(model)}; no API call")
        return
    if action in ("submit", "resubmit"):
        only = None
        if action == "resubmit":
            st = json.loads(rl.state_path().read_text())
            if st.get("status") == "submitting":
                from src.analysis.batch_io import pending_message

                click.secho(f"relabel: {pending_message(rl.state_path(), st)}", fg="red")
                sys.exit(1)
            only = set(st.get("collected", {}).get("failed_ids", []))
            if not only:
                click.echo("nothing to resubmit")
                return
        est = rl.estimate(rl.first_by_id(rl.posts_to_label(df, model, only), limit), model)
        click.echo(rl.estimate_line(est))
        if est["problem"]:
            click.secho(f"Refusing: {est['problem']}.", fg="red")
            sys.exit(1)
        n = est["calls"]
        if n and not yes and not click.confirm("Submit?", default=False):
            click.echo("Aborted.")
            return
        try:
            st = rl.submit(df, model=model, only_ids=only, limit=limit)
        except (RuntimeError, rl.OverCap) as e:  # open batch, no batch id, or over a cap
            click.secho(str(e), fg="red")
            sys.exit(1)
        click.echo(f"batch {st.get('batch_id')} {st.get('status')}  ({st.get('n_submitted')} requests)")
        return
    if action in ("status", "collect"):
        from pathlib import Path as _P
        try:
            st = (rl.status() if action == "status"
                  else rl.collect(_P(results_file) if results_file else None))
        except RuntimeError as e:  # a submit that recorded no batch id
            click.secho(str(e), fg="red")
            sys.exit(1)
    if action == "status":
        click.echo(f"batch {st['batch_id']}: {st['status']}  {st.get('counts')}")
        return
    if action == "collect":
        click.echo(f"batch {st['batch_id']}: {st['status']}  {st.get('collected') or st.get('counts')}")
        return
    if action == "merge":
        out = rl.merge(df, model)
        out.to_parquet(settings.SENTIMENT_OUTPUT, index=False)
        tag = rl.tag_for(model)
        click.echo(f"score_{tag} on {int(out[f'score_{tag}'].notna().sum())}/{len(out)} posts -> "
                   f"{settings.SENTIMENT_OUTPUT}")


# ── phases / reply-population / teacher-retest ─────────────────────

def _fmt_ci(r, k: str) -> str:
    return f"{r[k]:+.3f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"


def _phase_frame(source: str, score: str | None):
    """(frame, score column, group column) for `phases`: the X accounts
    (settings.STANCE_SCORE_COL by default) or Trump's own Truth Social feed
    (settings.TRUMP_STANCE_SCORE_COL). A column the frame lacks that a
    post-label job writes (score_opus_stance, score_opus55, ...) is joined
    from its label file onto the posts it labels (post_labels.attach)."""
    if source == "trump":
        df, col, group = (
            pd.read_parquet(settings.TRUMP_FEED_STANCE),
            score or settings.TRUMP_STANCE_SCORE_COL,
            "user",
        )
    else:
        df, col, group = _load_scored_frame(), score or settings.STANCE_SCORE_COL, None
    if col not in df.columns:
        from src.analysis.post_labels import attach

        try:
            df = attach(df, col)
        except (LookupError, ValueError) as e:
            hint = ""
            if source == "trump" and col == "score_opus":
                hint = (
                    ": `teacher-check --source trump --all` labels the feed, then `--merge` "
                    "writes score_opus onto it"
                )
            elif source == "x" and col == settings.STANCE_SCORE_COL:
                hint = ": `relabel merge` writes it (analyze rewrites the frame without it)"
            click.secho(f"{e}{hint}", fg="red")
            sys.exit(1)
    return df, col, group


def _war_posts_without(df, score: str, topic_source: str) -> int:
    """Posts with text in the phases (search rows out) that --topic flags as
    war posts but that have no `score`: a post-label column on fewer posts
    than the flag (the rater's labels are on the either candidates, the
    flag of record reaches the census's)."""
    from src.analysis import inference as inf

    d = df[inf.has_text(df["text"])]
    if "user" in d:
        d = d[~d["user"].astype(str).str.startswith("search:")]
    d = d[inf.assign_phase(d["created_at"]).notna()]
    if d.empty:
        return 0
    return int((inf.war_flag(d, topic_source) & d[score].isna()).sum())


def _score_coverage(df, score: str) -> tuple[int, int]:
    """(posts with text in the phases, of them with a `score`), search rows out."""
    from src.analysis import inference as inf

    d = df[inf.has_text(df["text"])]
    if "user" in d:
        d = d[~d["user"].astype(str).str.startswith("search:")]
    d = d[inf.assign_phase(d["created_at"]).notna()]
    return len(d), int(d[score].notna().sum())


@main.command()
@click.option("--source", type=click.Choice(["x", "trump"]), default="x", show_default=True,
              help="X broadcaster accounts, or Trump's own Truth Social feed")
@click.option("--by", "group", type=click.Choice(["tier", "user"]), default="tier", show_default=True)
@click.option("--score", default=None, help="Score column (default: stance of record for the source)")
@click.option(
    "--topic",
    "topic_source",
    type=click.Choice(["opus", "either", "llm", "keyword"]),
    default=lambda: settings.TOPIC_SOURCE,
    show_default="settings.TOPIC_SOURCE, opus",
    help="About-the-war flag: opus (the flag of record: Opus's stance-topic class says "
    "iran_war; a post with no label counts by either), llm (Haiku labels, strict), keyword "
    "(the pattern, loose), or either (Haiku OR the pattern)",
)
@click.option("--n-boot", default=settings.BOOTSTRAP_N, show_default=True)
@click.option(
    "--weights",
    type=click.Choice(["none", "design", "volume"]),
    default=lambda: settings.PHASE_WEIGHTS,
    show_default="settings.PHASE_WEIGHTS, none (the record)",
    help="Window weights for sampled X accounts (src/analysis/window_weights.py): none (every "
    "post weighs 1, the record), volume (X's count over the posts held in each 35 h window: "
    "accounts count by their real output) or design (each window weighs as its cap: dense "
    "stretches count like 5-a-window ones). Weighted runs write CSVs suffixed by the weighting",
)
def phases(
    source: str, group: str, score: str | None, topic_source: str, n_boot: int, weights: str
):
    """Stance by phase with account-day block-bootstrap 95% CIs, split into
    war posts and the rest, and each phase's change from the first split into
    topic-share and on-war stance effects. Writes CSVs to data/processed/
    (suffixed _<weighting>-weighted under --weights design|volume, so the raw
    files of record are never overwritten)."""
    from src.analysis import inference as inf
    from src.analysis.post_labels import column_owner

    df, score, default_group = _phase_frame(source, score)
    group = default_group or group
    weighted = weights != "none"
    if weighted:
        from src.analysis import window_weights as ww

        df, wtable = ww.attach(df, weights)
        if source == "trump":
            click.secho(
                "Trump's feed is read whole (no window grid): every post weighs 1, so these "
                "figures are the raw ones",
                fg="yellow",
            )
        else:
            for line in ww.summary(wtable, weights):
                click.echo(line)
    # A post-label column holds only the posts its job labels: every all-post
    # and share figure would be a figure over those under the same name.
    owner = column_owner(score)
    war_only = owner is not None
    # A stance-topic score is null off the Iran war, so its war posts are the
    # --topic flag AND Opus's iran_war class, whatever --topic says.
    topic_scored = war_only and owner[0].kind == "stance_topic"
    n_text, n_scored = _score_coverage(df, score)
    if n_scored < n_text:
        why = (
            " (its job scores only the posts its Opus topic class calls iran_war: only the "
            "war-post columns are reported)"
            if topic_scored
            else " (its job labels the war candidates only: only the war-post columns are "
            "reported)"
            if war_only
            else " (left out, not imputed)"
        )
        click.secho(
            f"{score} covers {n_scored} of {n_text} posts with text in the phases: the "
            f"rest leave every mean{why}",
            fg="yellow",
        )
    try:
        d = inf.prepare(df, score, group=group, topic_source=topic_source)
        if war_only:
            unscored = _war_posts_without(df, score, topic_source)
            if unscored:
                click.secho(
                    f"{unscored} war posts by --topic {topic_source} have no {score}: they "
                    "are left out of its war means",
                    fg="yellow",
                )
    except FileNotFoundError as e:  # --topic opus before any stance-topic label
        click.secho(str(e), fg="red")
        sys.exit(1)
    if weighted:
        try:
            ww.require(d)
        except ww.WeightsUnavailable as e:
            click.secho(str(e), fg="red")
            sys.exit(1)
    boot = inf.bootstrap_cells(d, score, n_boot=n_boot)
    stats, contrasts = inf.phase_stats(boot), inf.phase_contrasts(boot)
    gaps = inf.phase_gaps(boot, settings.PHASE_GAPS) if group == "tier" else pd.DataFrame()
    if war_only:
        stats, contrasts, gaps = (inf.war_posts_only(t) for t in (stats, contrasts, gaps))
    tag = f"{source}_{group}_{score}_{topic_source}"
    if weighted:
        tag += f"_{weights}-weighted"
        war_col = (
            "war is the war posts' count"
            if war_only
            else "war is the weighted war share (as the means)"
        )
        click.echo(
            f"\n{weights}-weighted (raw is the record): means and shares are weighted; n is "
            f"the post count, {war_col}, eff the war posts' effective number (Kish)"
        )
        if group == "tier" and source == "x":
            click.echo("Largest account share of each tier's war posts, raw -> weighted:")
            sh = ww.account_shares(d)
            for (g, p), t in sh.groupby(["group", "phase"], observed=True, sort=True):
                top = t.loc[t["share"].idxmax()]
                top_w = t.loc[t["share_w"].idxmax()]
                also = (
                    f" (largest weighted: @{top_w['user']} {top_w['share_w']:.0%})"
                    if top_w["user"] != top["user"]
                    else ""
                )
                click.echo(
                    f"  {g:22s}{p!s:22s}@{top['user']:16s}{top['share']:>5.0%} -> "
                    f"{top['share_w']:.0%}{also}"
                )
    stats.to_csv(settings.PROCESSED_DIR / f"phases_{tag}.csv", index=False)
    contrasts.to_csv(settings.PROCESSED_DIR / f"phase_contrasts_{tag}.csv", index=False)
    if not gaps.empty:
        gaps.to_csv(settings.PROCESSED_DIR / f"phase_gaps_{tag}.csv", index=False)

    chk = inf.topic_filter_check(d, score)
    if war_only:
        which = " (Opus classes them iran_war)" if topic_scored else ""
        click.echo(
            f"\n{len(d)} posts with {score}{which}, topic={topic_source}: "
            f"{chk['on_topic_share']:.0%} of them are war posts by that flag; the all-post, "
            "share and share-effect columns are left blank (NaN in the CSVs)"
        )
        if topic_scored and topic_source != "opus":
            src = " --source trump" if source == "trump" else ""
            ref = settings.STANCE_SCORE_COL
            if source == "trump":
                ref = settings.TRUMP_STANCE_SCORE_COL
            click.secho(
                f"{score} is null wherever Opus's topic class is not iran_war, so these war "
                f"posts are the {topic_source} flag AND Opus iran_war, not the {topic_source} "
                f"flag alone: set it against `phases{src} --score {ref} --topic opus` (the "
                "same war set once every post is labelled), not a --topic "
                f"{topic_source} phases",
                fg="yellow",
            )
        eff = f"{'eff':>7s}" if weighted else ""
        click.echo(
            f"\n{'group':22s}{'phase':22s}{'n':>6s}{'war':>6s}{eff}  {'war posts only':24s}"
        )
        for _, r in stats.iterrows():
            e = f"{r['neff_on']:>7.0f}" if weighted else ""
            click.echo(
                f"{r['group']:22s}{r['phase']!s:22s}{r['n']:>6d}{r['n_on']:>6d}{e}  "
                f"{_fmt_ci(r, 'mean_on'):24s}"
            )
        click.echo("\nWar-post stance change from the first phase:")
        for _, r in contrasts.iterrows():
            click.echo(f"{r['group']:22s}{r['phase']!s:22s}{_fmt_ci(r, 'on_topic_change'):24s}")
        if not gaps.empty:
            click.echo("\nGaps (war posts):")
            for _, r in gaps.iterrows():
                click.echo(f"{r['pair']:30s}{r['phase']!s:22s}{_fmt_ci(r, 'mean_on')}")
        return
    click.echo(f"\n{len(d)} posts, {score}, topic={topic_source}: {chk['on_topic_share']:.0%} about the war; "
               f"mean |stance| {chk['mean_abs_on']:.2f} on vs {chk['mean_abs_off']:.2f} off; "
               f"{chk['strong_captured']:.0%} of |stance|>=0.3 posts are flagged on-war")
    eff = f"{'eff':>7s}" if weighted else ""
    click.echo(f"\n{'group':22s}{'phase':22s}{'n':>6s}{'war':>6s}{eff}  {'all posts':24s}  {'war posts only':24s}")
    for _, r in stats.iterrows():
        e = f"{r['neff_on']:>7.0f}" if weighted else ""
        click.echo(f"{r['group']:22s}{str(r['phase']):22s}{r['n']:>6d}{r['share']:>6.0%}{e}  "
                   f"{_fmt_ci(r, 'mean_all'):24s}  {_fmt_ci(r, 'mean_on'):24s}")
    click.echo(f"\nChange from the first phase (all = share + on-war + off-war effects):")
    click.echo(f"{'group':22s}{'phase':22s}{'all':24s}{'share effect':24s}{'war-post stance change':24s}")
    for _, r in contrasts.iterrows():
        click.echo(f"{r['group']:22s}{str(r['phase']):22s}{_fmt_ci(r, 'all'):24s}"
                   f"{_fmt_ci(r, 'share_effect'):24s}{_fmt_ci(r, 'on_topic_change'):24s}")
    if not gaps.empty:
        click.echo(f"\nGaps:")
        for _, r in gaps.iterrows():
            click.echo(f"{r['pair']:30s}{str(r['phase']):22s}all {_fmt_ci(r, 'mean_all'):24s}"
                       f"war {_fmt_ci(r, 'mean_on')}")


@main.command("reply-population")
@click.option("--col", default=None,
              help="Scored reply column to weight (default settings.REPLY_POPULATION_COL, "
                   "the published figures' census)")
@click.option("--n-boot", default=settings.BOOTSTRAP_N, show_default=True)
@click.option(
    "--labels",
    "labels_version",
    type=click.Choice(["v1", "v2", "v2b"]),
    default=settings.REPLY_TEACHER_LABELS_VERSION,
    show_default=True,
    help="Reply label set to weight (settings.REPLY_TEACHER_LABELS_VERSION; v2 includes "
    "the fresh draws' labels, v2b is v2 without the praise rule)",
)
@click.option(
    "--first-draws",
    is_flag=True,
    help="Only the first random draws, not the fresh ones: set v2 against v1 or v2b "
    "on the same draws",
)
def reply_population_cmd(col: str, n_boot: int, labels_version: str, first_draws: bool):
    """Opus stance of each tracked post's whole reply audience, estimated from
    the Opus-labelled reply sample: direct (design-weighted labels of the
    random draws, first and fresh) and model-assisted (distilled census +
    weighted correction, at slope 1 and at a slope fit per post: greg), with
    bootstrap CIs. No API. The CSV name carries the label set past v1."""
    from src.analysis.inference import published_reply_estimator, reply_population

    col = col or settings.REPLY_POPULATION_COL
    try:
        published = published_reply_estimator()
    except ValueError as e:  # before the bootstrap and the CSV
        click.secho(str(e), fg="yellow")
        sys.exit(1)

    try:
        rp = reply_population(
            col=col,
            n_boot=n_boot,
            labels_version=labels_version,
            fresh=False if first_draws else None,
        )
    except FileNotFoundError as e:
        click.secho(str(e), fg="yellow")
        sys.exit(1)
    suffix = "" if labels_version == "v1" else f"_{labels_version}"
    suffix += "_first_draws" if first_draws else ""
    rp.to_csv(settings.PROCESSED_DIR / f"reply_population_{col}{suffix}.csv", index=False)
    click.echo(f"Opus labels: {labels_version}")
    click.echo(f"Opus-corrected: the {published}_* columns (settings.REPLY_POPULATION_ESTIMATOR)")
    click.echo(
        f"\n{'post':20s}{'replies':>8s}{'lab':>5s}  {'model mean':>10s}  {'Opus-corrected mean':24s}"
        f"{'model pro':>10s}  {'corrected pro':24s}{'model anti':>11s}  {'corrected anti'}"
    )
    for _, r in rp.iterrows():
        pro, pro_lo, pro_hi = (r[f"{published}_pro{s}"] for s in ("", "_lo", "_hi"))
        anti, anti_lo, anti_hi = (r[f"{published}_anti{s}"] for s in ("", "_lo", "_hi"))
        click.echo(
            f"{r['post']:20s}{r['n_replies']:>8d}{r['n_labelled']:>5d}  {r['model_mean']:>+10.3f}  "
            f"{_fmt_ci(r, f'{published}_mean'):24s}{r['model_pro']:>10.0%}  "
            f"{pro:.0%} [{pro_lo:.0%}, {pro_hi:.0%}]{'':8s}"
            f"{r['model_anti']:>11.0%}  {anti:.0%} [{anti_lo:.0%}, {anti_hi:.0%}]"
        )
    click.echo("\nDirect: the labels alone, weighted by bucket (n labelled, of them fresh draws):")
    click.echo(
        f"{'post':20s}{'lab':>6s}{'fresh':>6s}  {'mean':24s}{'pro':18s}{'anti':18s}{'neutral'}"
    )
    for _, r in rp.iterrows():
        click.echo(
            f"{r['post']:20s}{r['n_labelled']:>6d}{r['n_labelled_fresh']:>6d}  "
            f"{_fmt_ci(r, 'opus_mean'):24s}{_fmt_share(r, 'opus_pro'):18s}"
            f"{_fmt_share(r, 'opus_anti'):18s}{_fmt_share(r, 'opus_neutral')}"
        )
    click.echo(
        "\nCorrected at slope 1 (assisted) and at a slope fit per post (greg); "
        f"published: {published} (settings.REPLY_POPULATION_ESTIMATOR)"
    )
    click.echo(
        f"{'post':20s}{'outcome':9s}{'assisted':>9s}{'greg':>9s}{'direct':>9s}   "
        f"CI width: {'assisted':>9s}{'greg':>9s}{'direct':>9s}"
    )
    for _, r in rp.iterrows():
        for k in ("mean", "pro", "anti", "neutral"):
            est = [f"{e}_{k}" for e in ("assisted", "greg", "opus")]
            point = "".join(f"{r[e]:>+9.4f}" if k == "mean" else f"{r[e]:>9.4f}" for e in est)
            width = "".join(f"{r[e + '_hi'] - r[e + '_lo']:>9.4f}" for e in est)
            click.echo(f"{r['post']:20s}{k:9s}{point}{'':13s}{width}")


@main.command("reply-loyalty")
@click.option("--col", default=None,
              help="The scored reply column that defines the population, as reply-population "
                   "(default settings.REPLY_POPULATION_COL)")
@click.option("--n-boot", default=settings.BOOTSTRAP_N, show_default=True)
@click.option(
    "--labels",
    "labels_version",
    type=click.Choice(["v1", "v2", "v2b"]),
    default=settings.REPLY_TEACHER_LABELS_VERSION,
    show_default=True,
    help="Reply label set (v2 pools the fresh draws' labels)",
)
@click.option("--first-draws", is_flag=True, help="Only the first random draws")
def reply_loyalty_cmd(col: str, n_boot: int, labels_version: str, first_draws: bool):
    """Do loyal-looking repliers back the war more? The Opus stance of low-,
    medium- and high-loyalty repliers (bio keywords plus account age on
    settings.LOYALTY_REFERENCE_DATE) and high minus low, per tracked post,
    pooled, and within posts (averaged by post size), design-weighted with
    bootstrap CIs as reply-population. Free: no API. Aggregates only."""
    from src.analysis.inference import LOYALTY_TIERS, reply_loyalty

    col = col or settings.REPLY_POPULATION_COL

    try:
        rows, n = reply_loyalty(
            col=col,
            n_boot=n_boot,
            labels_version=labels_version,
            fresh=False if first_draws else None,
        )
    except FileNotFoundError as e:
        click.secho(str(e), fg="yellow")
        sys.exit(1)
    suffix = f"_{labels_version}" + ("_first_draws" if first_draws else "")
    rows.to_csv(settings.PROCESSED_DIR / f"reply_loyalty{suffix}.csv", index=False)
    draws = "first + fresh draws pooled" if n["pooled_fresh"] else "first draws"
    click.echo(
        f"Opus labels: {n['labels']} ({draws}); loyalty tiers with account age on {n['as_of']}"
    )
    click.echo(
        f"{n['n_replies']} replies with text from {n['repliers']} repliers; "
        f"{n['n_labelled']} labelled draws"
    )
    for t in (*LOYALTY_TIERS, "unknown"):
        click.echo(
            f"  {t:8s} {n[f'repliers_{t}']:>6d} repliers  {n[f'replies_{t}']:>6d} replies  "
            f"{n[f'labelled_{t}']:>5d} labelled"
        )
    if n["repliers_multi_tier"]:
        click.echo(
            f"  (a tier is per reply, from its account snapshot: {n['repliers_multi_tier']} "
            "repliers fall in more than one, so the tier counts add to more than the repliers)"
        )
    click.echo(
        f"\n{'post':20s}{'high lab':>9s}  {'low':22s}{'medium':22s}{'high':22s}{'high - low'}"
    )
    for _, r in rows.iterrows():
        if r["post"] == "within posts":
            note = "(each post's own gap, averaged by post size)"
            click.echo(f"\n{'within posts':31s}{note:66s}{_fmt_ci(r, 'high_minus_low')}")
            continue
        click.echo(
            f"{r['post']:20s}{int(r['labelled_high']):>9d}  {_fmt_ci(r, 'mean_low'):22s}"
            f"{_fmt_ci(r, 'mean_medium'):22s}{_fmt_ci(r, 'mean_high'):22s}"
            f"{_fmt_ci(r, 'high_minus_low')}"
        )


def _fmt_share(r, k: str) -> str:
    return f"{r[k]:.0%} [{r[k + '_lo']:.0%}, {r[k + '_hi']:.0%}]"


@main.command("reply-crowd")
@click.option(
    "--col",
    default=None,
    help="Census column for the GREG check (default settings.REPLY_POPULATION_COL)",
)
@click.option("--n-boot", default=settings.BOOTSTRAP_N, show_default=True)
@click.option(
    "--late-phase",
    default=None,
    help=f"A PHASES label (default settings.REPLY_CROWD_LATE_PHASE, "
    f"{settings.REPLY_CROWD_LATE_PHASE!r})",
)
@click.option("--per-account", is_flag=True, help="Each account once per post (robustness)")
@click.option("--no-robustness", is_flag=True, help="Record tables only")
def reply_crowd_cmd(
    col: str, n_boot: int, late_phase: str | None, per_account: bool, no_robustness: bool
):
    """Same accounts or a different crowd? Returners vs one-off repliers on the same post,
    and the move from the earlier posts to the late phase split into accounts seen in both
    periods and turnover, with a reference over every pair of posts. Opus v2 labels,
    post-stratified, bootstrap CIs. Free: no API. Aggregates only."""
    from src.analysis.reply_crowd import output_names, reply_crowd

    col = col or settings.REPLY_POPULATION_COL

    try:
        tables, n = reply_crowd(
            col=col,
            n_boot=n_boot,
            late_phase=late_phase,
            per_account=per_account,
            robustness=not no_robustness,
        )
    except (FileNotFoundError, ValueError) as e:
        click.secho(str(e), fg="yellow")
        sys.exit(1)
    names = output_names(col, per_account, late_phase)
    for key, df in tables.items():
        df.to_csv(settings.PROCESSED_DIR / names[key], index=False)
    _print_reply_crowd(tables, n)
    click.echo(f"\nWrote {', '.join(names[k] for k in tables)} to {settings.PROCESSED_DIR}")


def _ci_or_dash(r, k: str, pct: bool = False) -> str:
    v = r.get(k)
    if v is None or pd.isna(v):
        return "-"
    if pct:
        return f"{100 * v:+.1f} [{100 * r[k + '_lo']:+.1f}, {100 * r[k + '_hi']:+.1f}]"
    return _fmt_ci(r, k)


def _print_reply_crowd(tables: dict, n: dict) -> None:
    """reply-crowd's console report: aggregates only."""
    click.echo(
        f"Opus labels: {n['labels']} (first + fresh draws pooled: {n['n_first']} + "
        f"{n['n_fresh']}); post-stratified direct estimator (the record), {n['weight']} "
        f"weights, {n['n_boot']} replicates"
    )
    click.echo(
        f"{n['n_replies']} replies with text from {n['repliers']} repliers "
        f"({n['replies_all']} replies in all for the groups; {n['no_account']} with no "
        f"account); {n['n_labelled']} labelled draws"
    )
    click.echo("Earlier: " + ", ".join(f"{p} ({ph})" for p, ph in n["early"]))
    click.echo("Late:    " + ", ".join(f"{p} ({ph})" for p, ph in n["late"]))

    rt = tables["returners"]
    click.echo(
        "\nR1: returners (replied to another tracked post) minus one-off repliers, "
        "same post; points [95% CI], shares in points"
    )
    click.echo(
        f"{'post':36s}{'period':>8s}{'ret share':>10s}  {'mean gap':24s}"
        f"{'pro gap':24s}{'neutral gap'}"
    )
    for _, r in rt.iterrows():
        share = r.get("share_returner")
        share = f"{share:.0%}" if pd.notna(share) else ""
        click.echo(
            f"{r['post']:36s}{r['period'] or ''!s:>8s}{share:>10s}  "
            f"{_ci_or_dash(r, 'direct_mean_gap'):24s}{_ci_or_dash(r, 'direct_pro_gap', True):24s}"
            f"{_ci_or_dash(r, 'direct_neutral_gap', True)}"
        )
    w = rt.set_index("post").loc["within posts"]
    if "direct_mean_gap_acct_lo" in w:
        click.echo(
            f"  within posts, account-cluster interval: mean [{w['direct_mean_gap_acct_lo']:+.3f}, "
            f"{w['direct_mean_gap_acct_hi']:+.3f}]"
        )

    ch = tables["change"]
    rec = ch[(ch["contrast"] == "all earlier") & (ch["estimator"] == "direct")]
    if len(rec):
        r0 = rec.iloc[0]
        click.echo(
            f"\nR2: earlier posts -> late phase, all earlier as the base. Accounts seen in both "
            f"periods (any reply): {r0['accounts_both']}; with a reply with text, "
            f"{r0['accounts_both_late']} late ({r0['share_both_of_late_accounts']:.1%} of the late "
            f"accounts, {r0['share_both_of_late_replies']:.1%} of the late replies) and "
            f"{r0['accounts_both_earlier']} earlier ({r0['share_both_of_earlier_accounts']:.1%} "
            f"of the earlier accounts)"
        )
        click.echo(
            f"{'outcome':10s}{'earlier':>9s}{'late':>9s}  {'change':24s}"
            f"{'same accounts':24s}{'turnover':24s}{'did'}"
        )
        for k in ("neutral", "pro", "anti", "mean"):
            r = rec[rec["outcome"] == k].iloc[0]
            click.echo(
                f"{k:10s}{r['earlier']:>+9.3f}{r['late']:>+9.3f}  {_fmt_ci(r, 'change'):24s}"
                f"{_fmt_ci(r, 'same_accounts'):24s}{_fmt_ci(r, 'turnover'):24s}"
                f"{_fmt_ci(r, 'did')}"
            )
        click.echo("same accounts = post effect + change of mind: not separable")
        for k in ("neutral", "pro"):
            r = rec[rec["outcome"] == k].iloc[0]
            if "same_accounts_acct_lo" in r and pd.notna(r["same_accounts_acct_lo"]):
                click.echo(
                    f"  {k} account-cluster intervals: same accounts "
                    f"[{r['same_accounts_acct_lo']:+.3f}, {r['same_accounts_acct_hi']:+.3f}], "
                    f"turnover [{r['turnover_acct_lo']:+.3f}, {r['turnover_acct_hi']:+.3f}]"
                )
        a = ch[(ch["contrast"] == "all earlier") & (ch["estimator"] == "assisted")]
        for k in ("neutral", "pro"):
            ra = a[a["outcome"] == k]
            if len(ra):
                ra = ra.iloc[0]
                click.echo(
                    f"  {k} assisted (GREG): same accounts {_fmt_ci(ra, 'same_accounts')}, "
                    f"turnover {_fmt_ci(ra, 'turnover')}"
                )

    pr = tables["pairs"]
    summ = pr[pr["kind"].astype(str).str.startswith("summary:")]
    click.echo("\nReference: noise-corrected RMS of each term over the pairs of posts of a kind")
    for k in ("neutral", "pro"):
        for _, r in summ[summ["outcome"] == k].iterrows():
            if pd.isna(r.get("rms_corrected")):
                continue
            click.echo(
                f"  {k:8s}{r['kind'][8:]:16s}{r['term']:14s}{int(r['n_pairs']):>3d} pairs  "
                f"rms {r['rms_corrected']:.3f} [{r['rms_lo']:.3f}, {r['rms_hi']:.3f}] "
                f"(raw {r['rms_raw']:.3f})"
            )
    bm = ch[(ch["contrast"] == "benchmark") & (ch["estimator"] == "direct")]
    for k in ("neutral", "pro"):
        r = bm[bm["outcome"] == k]
        if len(r):
            r = r.iloc[0]
            click.echo(
                f"  benchmark ({r['early_posts']} -> {r['late_posts']}), {k}: change "
                f"{_fmt_ci(r, 'change')}, same accounts {_fmt_ci(r, 'same_accounts')}, "
                f"turnover {_fmt_ci(r, 'turnover')}"
            )

    pn = tables["panel"]
    parts = []
    for _, r in pn.iterrows():
        if pd.isna(r["r_opus"]):
            parts.append(f"{r['kind']} n/a ({r['accounts']} accounts)")
        else:
            parts.append(
                f"{r['kind']} {r['r_opus']:+.2f} [{r['r_opus_lo']:+.2f}, {r['r_opus_hi']:+.2f}] "
                f"({r['accounts']} accounts)"
            )
    click.echo("\nPanel (exploratory, post-centred r of the same account): " + "; ".join(parts))

    rb = tables.get("robustness")
    if rb is not None and len(rb):
        click.echo(
            "\nRobustness (R1 within-posts mean gap; R2 neutral / pro same accounts and turnover):"
        )
        cells = [
            ("R1", "within_posts_gap", "mean"),
            ("R2", "same_accounts", "neutral"),
            ("R2", "turnover", "neutral"),
            ("R2", "same_accounts", "pro"),
            ("R2", "turnover", "pro"),
        ]
        click.echo(f"{'variant':34s}" + "".join(f"{c[2] + ' ' + c[1][:9]:>26s}" for c in cells))
        for v, g in rb.groupby("variant", sort=False):
            line = f"{v[:33]:34s}"
            for t, term, k in cells:
                x = g[(g["table"] == t) & (g["term"] == term) & (g["outcome"] == k)]
                if len(x) and pd.notna(x.iloc[0]["value"]):
                    x = x.iloc[0]
                    line += f"{x['value']:>+8.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]"
                else:
                    line += f"{'-':>26s}"
            click.echo(line)


@main.command("teacher-retest")
@click.option("--model", default=settings.TEACHER_CHECK_MODEL, show_default=True)
def teacher_retest_cmd(model: str):
    """How much the Opus label moves when the same post is labelled twice
    (direct teacher check vs batch relabel). No API."""
    from src.analysis.inference import teacher_retest
    by, s = teacher_retest(model)
    click.echo(f"\n{model} test-retest on {s['n']} posts: {s['identical']:.0%} identical, "
               f"{s['within_0.1']:.0%} within 0.1, per-label noise SD {s['noise_sd_per_label']:.3f}, "
               f"mean shift {s['mean_shift']:+.3f}")
    click.echo(f"{'tier':22s}{'n':>6s}{'pearson':>9s}{'mae':>7s}{'sign agr':>10s}{'flips':>7s}")
    for tier, r in by.iterrows():
        click.echo(f"{tier:22s}{int(r['n']):>6d}{r['pearson']:>9.3f}{r['mae']:>7.3f}"
                   f"{r['sign_agreement']:>10.1%}{r['sign_flip_rate']:>7.1%}")


# ── export-web ──────────────────────────────────────────────────────

@main.command("export-web")
@click.option("--out", "out_dir", default=str(settings.WEB_EXPORT_DIR), show_default=True,
              type=click.Path(), help="Post folder in the dkweb repo")
def export_web_cmd(out_dir: str):
    """Write the chart JSON for the dkweb blog post (Observable Plot at build time)."""
    from pathlib import Path as _P
    from src.visualization.web_export import export
    for p in export(_P(out_dir)):
        click.echo(f"  {p}")


# ── backup ──────────────────────────────────────────────────────────

@main.command()
@click.option("--dry-run", is_flag=True, help="Show what would be uploaded")
def backup(dry_run: bool):
    """Sync data/raw, data/processed and data/models to the off-box S3 bucket
    (append-only, versioned). Run after any paid collect / relabel."""
    from src.backup import run
    failed = [(p, rc) for p, rc in run(dry_run=dry_run) if rc != 0]
    for p, rc in failed:
        click.secho(f"sync to {p} failed (exit {rc})", fg="red")
    if failed:
        sys.exit(1)
    click.secho("✓ backup synced" + (" (dry run)" if dry_run else ""), fg="green")


# ── topic-label ─────────────────────────────────────────────────────

@main.command("topic-label")
@click.argument(
    "action", type=click.Choice(["estimate", "submit", "status", "collect", "unjudgeable"])
)
@click.option("--yes", is_flag=True, help="Submit without the confirmation prompt")
@click.option(
    "--results-file",
    type=click.Path(exists=True),
    default=None,
    help="collect (or unjudgeable): read a downloaded results JSONL instead of streaming it",
)
@click.option(
    "--retry-unjudgeable",
    is_flag=True,
    help="(estimate / submit) Send the posts recorded as unjudgeable again",
)
def topic_label_cmd(action: str, yes: bool, results_file: str | None, retry_unjudgeable: bool):
    """Label every broadcaster post as about the Iran war or not (Haiku,
    Batch API). `phases` uses the labels to split stance changes into topic
    share and on-war stance. Steps: estimate -> submit -> status -> collect.
    Each answer with no verdict (link shares) is recorded, and a post with
    TOPIC_UNJUDGEABLE_MIN_ATTEMPTS of them on the same text counts as
    unjudgeable and is not sent again; `unjudgeable --results-file F`
    records an already collected batch's (free, no API)."""
    from pathlib import Path as _P

    from src.analysis import topic_label as tl

    if retry_unjudgeable and action not in ("estimate", "submit"):
        raise click.UsageError("--retry-unjudgeable goes with estimate / submit")
    if action == "unjudgeable":
        if not results_file:
            raise click.UsageError("unjudgeable needs --results-file")
        got = tl.unjudgeable_from_file(_P(results_file))
        click.echo(
            f"{got['recorded']} no-verdict answers recorded -> {tl.unjudgeable_path()}; "
            f"{got['unjudgeable']} of these posts now have "
            f"{settings.TOPIC_UNJUDGEABLE_MIN_ATTEMPTS}+ (unjudgeable: not sent again)"
        )
        return
    if action in ("estimate", "submit"):
        todo = tl.posts_to_label(retry_unjudgeable=retry_unjudgeable)
        n = len(todo)
        click.echo(
            f"{n} posts to label with {settings.LLM_MODEL}; batch cost ≈ ${tl.estimate_cost(n):.2f}, "
            f"ceiling ${tl.ceiling_cost(todo):.2f} (caps {settings.TOPIC_LABEL_MAX_CALLS:,} calls, "
            f"${settings.TOPIC_LABEL_MAX_USD:.2f}); no API call"
        )
        problem = tl.cap_problem(todo) if n else None
        if problem:
            click.secho(f"{'Over the caps' if action == 'estimate' else 'Refusing'}: {problem}.",
                        fg="red")
            if action == "submit":
                sys.exit(1)
        if not retry_unjudgeable:
            skipped = int(tl.skipped_unjudgeable(tl.posts_to_label(retry_unjudgeable=True)).sum())
            if skipped:
                click.echo(
                    f"{skipped} posts recorded as unjudgeable are left out "
                    "(--retry-unjudgeable sends them again)"
                )
        if action == "estimate" or n == 0:
            return
        if not yes and not click.confirm("Submit?", default=False):
            click.echo("Aborted.")
            return
        try:
            st = tl.submit(retry_unjudgeable=retry_unjudgeable)
        except RuntimeError as e:  # a batch still open, or a submit with no batch id
            click.secho(str(e), fg="red")
            sys.exit(1)
        click.echo(f"batch {st['batch_id']} {st['status']}  ({st['n_submitted']} requests)")
        return
    try:
        st = (tl.status() if action == "status"
              else tl.collect(_P(results_file) if results_file else None))
    except RuntimeError as e:  # a submit that recorded no batch id
        click.secho(str(e), fg="red")
        sys.exit(1)
    click.echo(f"batch {st['batch_id']}: {st['status']}  {st.get('collected') or st.get('counts')}")


# ── score-posts / reply-teacher-check ─────────────────────────────

@main.command("score-posts")
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path(), help="Output parquet")
@click.option(
    "--model-dir",
    default=None,
    help=f"Distilled model dir (default MODELS_DIR/{settings.DISTILLED_SCORER_DIR}, "
    "the scorer of record)",
)
@click.option("--col", default=settings.DISTILLED_SCORER_COL, show_default=True)
@click.option(
    "--max-len",
    type=int,
    default=None,
    help="Token cap at inference (default: the model's training length, recipe.txt)",
)
def score_posts_cmd(inputs, out: str, model_dir: str | None, col: str, max_len: int | None):
    """Score raw JSONL post files (e.g. Trump's Truth Social feed) with a distilled model (GPU).
    A column recorded (the _columns.json beside --out) or known
    (settings.DISTILLED_COLUMN_MODELS) as another model's is refused."""
    from pathlib import Path as _P
    from src.analysis.stance_local import ScoringRefused, score_post_file

    try:
        df = score_post_file(
            [_P(i) for i in inputs],
            _P(out),
            _P(model_dir) if model_dir else None,
            col=col,
            max_len=max_len,
        )
    except ScoringRefused as e:  # another model's column, no model there
        click.secho(str(e), fg="red")
        sys.exit(1)
    click.echo(f"{len(df)} posts -> {out}; mean {col} = {df[col].mean():+.3f}")


@main.command("reply-teacher-check")
@click.option("--model", default=settings.TEACHER_CHECK_MODEL, show_default=True)
@click.option("--col", default="score_opus_distilled", show_default=True,
              help="Reply column to test against the teacher")
@click.option("--v2", "v2", is_flag=True,
              help="Label with the full reply and the Trump post it answers into the v2 file "
                   "(the v1 labels are left as they are)")
@click.option("--estimate", is_flag=True, help="(--v2) Count and price the calls; no API call")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="(--v2) Pilot: label only the first N replies still to do, dealt across posts")
@click.option("--yes", is_flag=True, help="(--v2) Run without the confirmation prompt")
@click.option("--batch", type=click.Choice(["submit", "status", "collect"]), default=None,
              help="(--v2) Through the Message Batches API at half price: submit the replies still "
                   "to label, poll, then collect into the same v2 labels and report")
@click.option("--results-file", type=click.Path(exists=True), default=None,
              help="(--batch collect) Read a downloaded results JSONL instead of streaming it")
@click.option("--report", is_flag=True,
              help="(--v2) Rebuild the report from the cached v2 labels; no API call")
@click.option(
    "--keep-batch",
    is_flag=True,
    help="(--batch collect) Keep the batch on the API; by default it is deleted once "
    "collected, so the replies are not kept there for 29 days",
)
def reply_teacher_check_cmd(
    model: str,
    col: str,
    v2: bool,
    estimate: bool,
    limit: int | None,
    yes: bool,
    batch: str | None,
    results_file: str | None,
    report: bool,
    keep_batch: bool,
):
    """Relabel the reply stance sample with the teacher and report how well
    the distilled reply scores reproduce it (domain-shift check). API only.
    v1 (default) is the broadcaster prompt on the stored first 100 characters;
    --v2 sends the full reply with its parent post and compares with v1,
    direct or, with --batch, at batch prices."""
    if not v2:
        if estimate or limit or yes or batch or results_file or report or keep_batch:
            raise click.UsageError(
                "--estimate, --limit, --yes, --batch, --results-file, "
                "--report and --keep-batch go with --v2"
            )
        _reply_teacher_v1(model, col)
        return
    from src.analysis import stance_local as sl
    _check_batch_flags(batch, results_file, report, estimate=estimate, limit=limit)
    if keep_batch and batch != "collect":
        raise click.UsageError("--keep-batch goes with --batch collect")
    if report:
        _print_reply_v2_report(sl.reply_teacher_v2_report(model, col), col, model)
        return
    if batch in ("status", "collect"):
        _batch_poll(
            "reply_v2",
            batch,
            results_file,
            lambda rep, st: _print_reply_v2_report(rep, st["params"]["col"], st["model"]),
            keep_batch=keep_batch,
            again="reply-teacher-check --v2 --batch collect",
        )
        return
    est = sl.reply_teacher_v2_estimate(model=model, limit=limit)
    click.echo(f"reply sample: {est['sampled']} replies, {est['no_text']} without text (skipped), "
               f"{est['with_text']} with text, {est['cached']} cached in v2; cap {est['cap']}")
    click.echo(f"to do by post: {est['todo_by_post']}")
    click.echo(_fmt_estimate(est))
    if batch:
        click.echo(_fmt_batch_estimate(est))
    click.echo(_fmt_pilot_estimate(est, bool(batch)))
    if sl.open_batch("reply_v2"):
        if estimate:
            click.secho("a v2 batch is open: these calls include its requests", fg="yellow")
        else:
            _refuse_open_batch("reply_v2", "a new batch" if batch else "a direct run")
    _refuse_over_cap(est["todo"], est["cap"],
                     "raise REPLY_TEACHER_V2_MAX_CALLS deliberately or use --limit")
    if estimate or not _confirm_paid(est["todo"], yes):
        return
    if batch == "submit":
        params = {"seed": settings.TEACHER_SAMPLE_SEED, "col": col}
        st = sl.teacher_batch_submit("reply_v2", params=params, model=model, limit=limit)
        _echo_submitted(st, "reply-teacher-check --v2 --batch status / collect")
        return
    rep = sl.reply_teacher_check_v2(model=model, col=col, limit=limit)
    _print_reply_v2_report(rep, col, model)


def _print_reply_v2_report(rep: dict, col: str, model: str) -> None:
    if not rep["n"]:
        click.secho("no v2 labels yet (every call failed?)", fg="yellow")
        return
    d, v = rep["distilled_vs_teacher"], rep["roberta_valence_vs_teacher"]
    click.echo(f"\n{col} vs {model} v2 labels on {rep['n']} replies: pearson {d['pearson']:.3f}, "
               f"sign agr {d['sign_agreement']:.1%}, flips {d['sign_flip_rate']:.1%}")
    click.echo(f"RoBERTa valence vs v2 (same rows): pearson {v['pearson']:.3f}, "
               f"sign agr {v['sign_agreement']:.1%}, flips {v['sign_flip_rate']:.1%}")
    if "v1_vs_v2" in rep:
        a = rep["v1_vs_v2"]
        click.echo(f"v1 vs v2 labels on {a['n']} replies: pearson {a['pearson']:.3f}, "
                   f"sign agr {a['sign_agreement']:.1%}, flips {a['sign_flip_rate']:.1%}")
        for r in rep["v1_vs_v2_by_input"]:
            click.echo(f"  v1 saw the {r['v1_input']}: n {r['n']}, pearson {r['pearson']:.3f}, "
                       f"flips {r['sign_flip_rate']:.1%}")
        click.echo(f"\n{'post':22s}{'n':>5s}{'v1 mean':>9s}{'v2 mean':>9s}{'v1 pro':>8s}{'v2 pro':>8s}"
                   f"{'v1 anti':>9s}{'v2 anti':>9s}")
        for r in rep["v1_vs_v2_by_post"]:
            click.echo(f"{r['post']:22s}{r['n']:>5d}{r['v1_mean']:>+9.3f}{r['v2_mean']:>+9.3f}"
                       f"{r['v1_pro']:>8.0%}{r['v2_pro']:>8.0%}{r['v1_anti']:>9.0%}{r['v2_anti']:>9.0%}")


def _reply_teacher_v1(model: str, col: str) -> None:
    """reply-teacher-check without --v2: the 2026-09 run, unchanged."""
    from src.analysis.stance_local import reply_teacher_check
    rep = reply_teacher_check(model=model, col=col)
    d, v = rep["distilled_vs_teacher"], rep["roberta_valence_vs_teacher"]
    click.echo(f"\n{col} vs {model} on {rep['n']} replies: pearson {d['pearson']:.3f}, "
               f"sign agr {d['sign_agreement']:.1%}, flips {d['sign_flip_rate']:.1%}")
    click.echo(f"RoBERTa valence vs {model} (same rows): pearson {v['pearson']:.3f}, "
               f"sign agr {v['sign_agreement']:.1%}, flips {v['sign_flip_rate']:.1%}")
    click.echo(f"\n{'post':22s}{'n':>5s}{'pearson':>9s}{'sign agr':>10s}{'flips':>7s}")
    for r in rep["by_post"]:
        click.echo(f"{r['tier']:22s}{r['n']:>5d}{r['pearson']:>9.3f}{r['sign_agreement']:>10.1%}{r['sign_flip_rate']:>7.1%}")


# ── reply-label / reply-fresh-sample (src/analysis/reply_labels.py) ──

REPLY_LABEL_JOBS = ("v2b", "cat-v2", "v2-fresh", "v2-rater")  # reply_labels.JOBS (a test checks)


def _fmt_reply_job_estimate(est: dict) -> list[str]:
    u = settings.REPLY_V2_BATCH_USAGE
    seen = "fresh draws" if est["ids"] == "fresh" else "stance sample"
    pv = (
        " (a preview: posts without recorded fresh draws are drawn as `reply-fresh-sample` "
        "would draw them, nothing written)"
        if est["preview"]
        else ""
    )
    caps = f"cap {est['cap']} calls" + (f", ${est['usd_cap']:g}" if est["usd_cap"] else "")
    if est["run_caps"]:
        caps += " for the whole run"
    lines = [
        (
            f"reply-label {est['job']} ({est['prompt_version']}, {est['model']}): {seen}{pv}: "
            f"{est['inputs']} replies, {est['no_text']} without text (skipped), "
            f"{est['with_text']} with text, {est['labelled']} labelled by this prompt and model; "
            f"{caps}"
        ),
        f"to do by post: {est['todo_by_post']}",
        (
            f"{est['calls']} calls: ~{est['input_tokens']:,} input + ~{est['output_tokens']:,} "
            f"output tokens ≈ ${est['usd_batch']:.2f} at batch prices with the prefix cache on "
            f"{', '.join(est['cached_posts']) or 'no post'} (ceiling ≈ "
            f"${est['usd_batch_ceiling']:.2f}: no cache hits, every request there writes the "
            f"prefix; ≈ ${est['usd_direct_ceiling']:.2f} direct); no API call"
        ),
        (
            f"calibrated on the 2026-10-05 v2 batch: each post's prefix tokens, "
            f"{u['tokens_per_reply_char']:.3f} tokens per reply character, "
            f"{est['output_tokens_per_call']:g} output tokens a call "
            f"({est['output_tokens_ceiling_per_call']:g} at the ceiling), a cache read on "
            f"{est['cache_hit_share']:.0%} of a post's calls where its prefix reaches "
            f"{est['cache_min_tokens']} tokens; ${est['price_in_per_mtok']:g} / "
            f"${est['price_out_per_mtok']:g} per MTok x {est['batch_discount']:g}"
        ),
    ]
    if est["run_caps"]:
        lines.append(
            f"the run so far: {est['prior_batches']} batches, {est['prior_calls']} calls, "
            f"${est['prior_usd_batch']:.2f}; with these {est['run_calls']} calls, ceiling "
            f"${est['run_usd_ceiling']:.2f}"
        )
    if not est["output_measured"] and est["job"] != "cat-v2":
        lines.append(
            f"token counts are {settings.REPLY_V2_BATCH_USAGE['model']}'s: {est['model']}'s "
            "output length is unmeasured (pilot with --limit)"
        )
    elif est["model"] != settings.REPLY_V2_BATCH_USAGE["model"]:
        lines.append(f"input token counts are {settings.REPLY_V2_BATCH_USAGE['model']}'s")
    if est["job"] == "cat-v2":
        lines.append(
            "output tokens for categories are unmeasured (settings.REPLY_CAT_EST_OUTPUT_TOKENS)"
        )
    return lines


@main.command("reply-label")
@click.argument("action", type=click.Choice(["estimate", "submit", "status", "collect", "report"]))
@click.option(
    "--job",
    "job_name",
    type=click.Choice(REPLY_LABEL_JOBS),
    required=True,
    help="v2b: v2 without the praise rule; cat-v2: the six reply categories with the "
    "parent post; v2-fresh: v2 on the fresh random draws; v2-rater: v2 on the second "
    "rater's model",
)
@click.option(
    "--model",
    default=None,
    help="Labels go to a file named for the model: another model is another file "
    f"(default {settings.TEACHER_CHECK_MODEL}; v2-rater {settings.SECOND_RATER_MODEL})",
)
@click.option(
    "--post",
    default=None,
    help="(estimate / submit) Only this tracked post's replies: one batch per post",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="(estimate / submit) Pilot: the first N still to do, dealt across posts",
)
@click.option("--yes", is_flag=True, help="(submit) Submit without the confirmation prompt")
@click.option(
    "--results-file",
    type=click.Path(exists=True),
    default=None,
    help="(collect) Read a downloaded results JSONL instead of streaming it",
)
@click.option(
    "--keep-batch",
    is_flag=True,
    help="(collect) Keep the batch on the API for now; by default it is deleted once "
    "collected, so the replies are not kept there for 29 days. A later collect "
    "without it, or the next submit, deletes it",
)
def reply_label_cmd(
    action: str,
    job_name: str,
    model: str,
    post: str | None,
    limit: int | None,
    yes: bool,
    results_file: str | None,
    keep_batch: bool,
):
    """Opus labels on Truth Social replies through the Message Batches API,
    one job per prompt and id source, each in its own label file: estimate
    (no API call) -> submit -> status -> collect (-> report, no call).
    Paid: estimate first and ask (AGENTS.md)."""
    from src.analysis import reply_labels as rl
    from src.analysis import stance_local as sl

    j = rl.job(job_name)
    model = model or j.default_model()
    if action in ("status", "collect", "report") and (post or limit or yes):
        raise click.UsageError("--post, --limit and --yes go with estimate / submit")
    if results_file and action != "collect":
        raise click.UsageError("--results-file goes with collect")
    if keep_batch and action != "collect":
        raise click.UsageError("--keep-batch goes with collect")
    if action == "report":
        for line in rl.summary_lines(rl.job_report(j.name, model)):
            click.echo(line)
        return
    if action in ("status", "collect"):
        _batch_poll(
            j.check,
            action,
            results_file,
            lambda rep, st: [click.echo(x) for x in rl.summary_lines(rep)],
            keep_batch=keep_batch,
            again=f"reply-label collect --job {j.name}",
        )
        return
    try:
        est = rl.job_estimate(j.name, model=model, post=post, limit=limit)
    except (FileNotFoundError, LookupError, ValueError) as e:
        click.secho(str(e), fg="red")
        sys.exit(1)
    for line in _fmt_reply_job_estimate(est):
        click.echo(line)
    if sl.open_batch(j.check):
        if action == "estimate":
            click.secho(f"a {j.check} batch is open: these calls include its requests", fg="yellow")
        else:
            _refuse_open_batch(j.check, "a new batch")
    _refuse_over_cap(
        est["run_calls"],
        est["cap"],
        f"raise {j.cap_setting} deliberately"
        + (" (it bounds the whole run)" if est["run_caps"] else ", or use --post / --limit"),
    )
    if est["usd_cap"] is not None and est["run_usd_ceiling"] > est["usd_cap"]:
        so_far = " with the run's earlier batches" if est["prior_calls"] else ""
        click.secho(
            f"${est['run_usd_ceiling']:.2f} at the ceiling{so_far} is over the "
            f"${est['usd_cap']:g} cap: raise {j.usd_cap_setting} deliberately"
            + ("" if est["run_caps"] else ", or use --post / --limit"),
            fg="red",
        )
        sys.exit(1)
    if action == "estimate":
        if est["problem"]:
            click.secho(f"a submit would refuse: {est['problem']}", fg="yellow")
        return
    if est["preview"]:
        click.secho(
            "no fresh draws recorded for some posts: run `reply-fresh-sample` first", fg="red"
        )
        sys.exit(1)
    if est["problem"]:
        click.secho(est["problem"], fg="red")
        sys.exit(1)
    if not _confirm_paid(est["todo"], yes):
        return
    params = {"seed": settings.TEACHER_SAMPLE_SEED, "post": post}
    try:
        st = sl.teacher_batch_submit(
            j.check,
            params=params,
            model=model,
            max_tokens=settings.REPLY_LABEL_MAX_TOKENS,
            limit=limit,
        )
    except RuntimeError as e:  # a cap, a guard, or an earlier batch still to delete
        click.secho(str(e), fg="red")
        sys.exit(1)
    _echo_submitted(
        st, f"reply-label status --job {j.name}, then reply-label collect --job {j.name}"
    )


POST_LABEL_JOBS = (
    "stance-topic",
    "rater",
    "stance-topic-nohandle",
    "stance-topic-census",
)  # post_labels.JOBS (a test checks)


def _fmt_post_pilot(p: dict) -> str:
    return (
        f"pilot at max_tokens {p['max_tokens']}: {p['calls']} calls ({p['billed']} billed, "
        f"{p['kept']} kept, failed {p['failed'] or 0}); input {p['input_tokens_per_call']:.0f} "
        f"tokens a call ({p['input_scale']:.3f} x the estimate's), output {p['output_mean']:.1f} "
        f"a call (p95 {p['output_p95']:.0f}, max {p['output_max']}); stop reasons "
        f"{p['stop_reasons']}; ${p['usd_direct']:.3f} direct"
    )


def _fmt_post_estimate(est: dict) -> list[str]:
    fit = settings.POST_PROMPT_TOKEN_FIT
    pv = " (a preview: the first pilot or submit records the draw)" if est["preview"] else ""
    lines = [
        (
            f"post-label {est['job']} ({est['prompt_version']}, {est['model']}, effort "
            f"{est['effort']}, max_tokens {est['max_tokens']}): columns "
            f"{', '.join(est['columns'].values())} in {est['labels_file']}"
        ),
        (
            f"posts{pv}: {est['posts']}; {est['labelled']} labelled by this prompt and model; "
            f"cap {est['cap']} calls, ${est['usd_cap']:g}"
        ),
        f"to do by set: { {k: v['calls'] for k, v in est['by_set'].items()} }",
        (
            f"{est['calls']} calls: ~{est['input_tokens']:,} input + ~{est['output_tokens']:,} "
            f"output tokens ≈ ${est['usd_batch']:.2f} at batch prices (ceiling "
            f"${est['usd_batch_ceiling']:.2f}; ≈ ${est['usd_direct']:.2f} direct); no API call"
        ),
        (
            f"input: {fit['x']['tokens_per_char']:g} (X) / {fit['trump']['tokens_per_char']:g} "
            f"(Trump) tokens an llm_prompt character + {fit['x']['fixed_tokens']:g} / "
            f"{fit['trump']['fixed_tokens']:g}, other characters at "
            f"{fit['instruction_chars_per_token']:g} a token, x {est['input_scale']:.3f}; output "
            f"{est['output_tokens_per_call']:.1f} tokens a call: {est['output_basis']}; "
            f"${est['price_in_per_mtok']:g} / ${est['price_out_per_mtok']:g} per MTok x "
            f"{est['batch_discount']:g}"
        ),
    ]
    if est["prior_calls"]:
        lines.append(
            f"the run so far (pilots and {est['prior_batches']} batches, any model): "
            f"{est['prior_calls']} calls, ${est['prior_usd']:.2f}; with these "
            f"{est['run_calls']} calls, ceiling ${est['run_usd_ceiling']:.2f}"
        )
    if est["pilot"]:
        who = f"{est['measured_by']}'s " if est.get("measured_by") else ""
        lines.append(who + _fmt_post_pilot(est["pilot"]))
    b = est.get("measure_batch")
    if b:
        lines.append(
            f"{b['job']}'s collected batches ({b['batches']}): {b['calls']} calls, input "
            f"{b['input_tokens_billed'] / b['calls']:.0f} tokens a call ({b['input_scale']:.3f} "
            f"x the estimate's; cache reads {b['cache_read_tokens']:,}, writes "
            f"{b['cache_write_tokens']:,}), output {b['output_mean']:.1f} a call (p95 "
            f"{b['output_p95'] or float('nan'):.0f}); stop reasons {b['stop_reasons']}; "
            f"${b['usd_batch']:.2f} billed"
        )
    return lines


@main.command("post-label")
@click.argument(
    "action", type=click.Choice(["estimate", "pilot", "submit", "status", "collect", "report"])
)
@click.option(
    "--job",
    "job_name",
    type=click.Choice(POST_LABEL_JOBS),
    required=True,
    help="stance-topic: topic class + position on the Iran war, with the handle (war "
    "candidates + random unflagged posts); rater: the score_opus prompt on the second "
    "rater's model (war candidates); stance-topic-nohandle: stance-topic without the "
    "handle on a paired subsample; stance-topic-census: stance-topic on every other post "
    "with text, into its label file (no pilot: stance-topic's pilot and batch measure it)",
)
@click.option(
    "--model",
    default=None,
    help=f"Default: {settings.TEACHER_CHECK_MODEL}; rater {settings.SECOND_RATER_MODEL}. "
    "Another model is another label file and columns",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="(estimate / submit) The first N still to do, dealt across sets, sources and tiers",
)
@click.option(
    "--n",
    "pilot_n",
    type=click.IntRange(min=1, max=settings.POST_PILOT_MAX_CALLS),
    default=settings.POST_PILOT_N,
    show_default=True,
    help="(pilot) Direct calls that measure the billed tokens and how answers stop",
)
@click.option("--yes", is_flag=True, help="(pilot / submit) Without the confirmation prompt")
@click.option(
    "--results-file",
    type=click.Path(exists=True),
    default=None,
    help="(collect) Read a downloaded results JSONL instead of streaming it",
)
def post_label_cmd(
    action: str,
    job_name: str,
    model: str | None,
    limit: int | None,
    pilot_n: int,
    yes: bool,
    results_file: str | None,
):
    """Alternate raters on broadcaster posts, each job in its own label file
    and columns, never score_opus: estimate (no API call) -> pilot (direct,
    measures tokens) -> submit -> status -> collect (-> report, no call).
    `phases --score <column>` and `phases --topic opus` read the labels.
    Paid: estimate first and ask (AGENTS.md)."""
    from src.analysis import post_labels as pl
    from src.analysis import stance_local as sl

    j = pl.job(job_name)
    model = model or j.default_model()
    if action in ("status", "collect", "report") and (limit or yes):
        raise click.UsageError("--limit and --yes go with estimate / pilot / submit")
    if results_file and action != "collect":
        raise click.UsageError("--results-file goes with collect")
    if limit and action == "pilot":
        raise click.UsageError("a pilot takes --n, not --limit")
    if action == "pilot" and j.shares:
        click.secho(
            f"{j.name} takes no pilot: {j.shares}'s pilot and collected batches (the same "
            f"prompt and model) measure its output; `post-label submit --job {j.name} --limit "
            "N` sends a small batch first",
            fg="red",
        )
        sys.exit(1)
    if action == "report":
        try:
            rep = pl.job_report(j.name, model)
        except (FileNotFoundError, LookupError, ValueError) as e:
            click.secho(str(e), fg="red")
            sys.exit(1)
        for line in pl.summary_lines(rep):
            click.echo(line)
        return
    if action in ("status", "collect"):
        _batch_poll(
            j.check,
            action,
            results_file,
            lambda rep, st: [click.echo(x) for x in pl.summary_lines(rep)],
            again=f"post-label collect --job {j.name}",
        )
        return
    try:
        est = pl.job_estimate(j.name, model, limit=pilot_n if action == "pilot" else limit)
    except (FileNotFoundError, LookupError, KeyError, ValueError) as e:
        click.secho(str(e), fg="red")
        sys.exit(1)
    for line in _fmt_post_estimate(est):
        click.echo(line)
    if sl.open_batch(j.check):
        if action == "estimate":
            click.secho(f"a {j.check} batch is open: these calls include its requests", fg="yellow")
        else:
            _refuse_open_batch(j.check, "a pilot" if action == "pilot" else "a new batch")
    for other in pl.sharing_checks(j):  # same label file: a post could be paid for twice
        if sl.open_batch(other):
            if action == "estimate":
                click.secho(
                    f"a {other} batch is open on the same label file: these calls include "
                    "its requests, and a submit waits for its collect",
                    fg="yellow",
                )
            else:
                _refuse_open_batch(other, "a pilot" if action == "pilot" else "a new batch")
    if action == "pilot":
        click.echo(f"pilot: {est['todo']} direct calls ≈ ${est['usd_direct']:.2f}")
        if not _confirm_paid(est["todo"], yes):
            return
        try:
            got = pl.run_pilot(j.name, model, pilot_n)
        except (RuntimeError, ValueError) as e:
            click.secho(str(e), fg="red")
            sys.exit(1)
        if got:
            click.echo(_fmt_post_pilot(got))
            if got["stop_reasons"].get("max_tokens"):
                click.secho(
                    "answers stopped at max_tokens: raise POST_LABEL_MAX_TOKENS and pilot again "
                    "before any batch",
                    fg="yellow",
                )
        click.echo("the run, calibrated on the pilot:")
        for line in _fmt_post_estimate(pl.job_estimate(j.name, model))[2:4]:
            click.echo(line)
        return
    over = []
    so_far = " with the run so far" if est["prior_calls"] else ""
    if est["run_calls"] > est["cap"]:
        over.append(
            f"{est['run_calls']} calls{so_far} is over the cap ({est['cap']}): raise "
            f"{j.cap_setting} deliberately (it bounds the whole run)"
        )
    if est["run_usd_ceiling"] > est["usd_cap"]:
        over.append(
            f"${est['run_usd_ceiling']:.2f} at the ceiling{so_far} is over the "
            f"${est['usd_cap']:g} cap: raise {j.usd_cap_setting} deliberately (it bounds the "
            "whole run)" + ("" if est["output_measured"] else "; a pilot replaces the guess")
        )
    if est["problem"]:
        over.append(est["problem"])
    if action == "estimate":
        for why in over:
            click.secho(f"a submit would refuse: {why}", fg="yellow")
        return
    if over:
        for why in over:
            click.secho(why, fg="red")
        sys.exit(1)
    if not _confirm_paid(est["todo"], yes):
        return
    pl.freeze_sets(j)
    try:
        st = sl.teacher_batch_submit(
            j.check,
            params={"seed": settings.TEACHER_SAMPLE_SEED},
            model=model,
            max_tokens=settings.POST_LABEL_MAX_TOKENS,
            effort=settings.POST_LABEL_EFFORT,
            limit=limit,
        )
    except (RuntimeError, FileNotFoundError) as e:
        click.secho(str(e), fg="red")
        sys.exit(1)
    _echo_submitted(st, f"post-label status --job {j.name}, then post-label collect --job {j.name}")


@main.command("reply-fresh-sample")
@click.option(
    "--n",
    "n_per_post",
    default=settings.REPLY_FRESH_PER_POST,
    show_default=True,
    type=click.IntRange(min=1, max=settings.REPLY_FRESH_PER_POST),
    help="Replies to draw per tracked post (at most REPLY_FRESH_PER_POST)",
)
@click.option("--dry-run", is_flag=True, help="Show the draw; record nothing")
def reply_fresh_sample_cmd(n_per_post: int, dry_run: bool):
    """Draw a second random sample of replies with text per tracked post,
    in proportion to its valence buckets, from those not already among the
    first draws (fixed seed), and record it in its own manifest before any
    of it is sent. A post already recorded is never redrawn. Refuses to
    record a manifest whose run would pass REPLY_FRESH_MAX_CALLS or, at the
    no-call ceiling, REPLY_FRESH_MAX_USD. Free: no API. Then
    `reply-label estimate|submit --job v2-fresh --post <slug>`."""
    from src.analysis.inference import draw_fresh_sample, fresh_draws_path
    from src.analysis.reply_labels import refuse_fresh_run

    try:
        draws, summary = draw_fresh_sample(
            n_per_post=n_per_post, write=not dry_run, check=refuse_fresh_run
        )
    except (ValueError, LookupError) as e:
        click.secho(f"nothing recorded: {e}", fg="red")
        sys.exit(1)
    click.echo(f"{'post':22s}{'bucket':12s}{'with text':>10s}{'first draws':>12s}{'drawn':>7s}")
    for r in summary.itertuples():
        frozen = "  (recorded before: frozen)" if r.frozen else ""
        click.echo(
            f"{r.post:22s}{r.bucket:12s}{r.with_text:>10d}{r.first_draws:>12d}{r.drawn:>7d}{frozen}"
        )
    click.echo(
        f"{len(draws)} fresh draws"
        + (" (dry run: nothing recorded)" if dry_run else f" in {fresh_draws_path()}")
    )


# ── status ──────────────────────────────────────────────────────────


@main.command()
def status():
    """Report what's been collected and what's still missing."""
    cached_files = list(settings.X_RAW_DIR.glob("*.jsonl"))
    cached_handles = {f.stem for f in cached_files if not f.stem.startswith("search_")}
    cached_searches = {f.stem.replace("search_", "").replace("_", " ")
                       for f in cached_files if f.stem.startswith("search_")}

    click.echo("\n=== Collection status ===")
    for tier, handles in X_ACCOUNTS.items():
        click.echo(f"\n{tier}:")
        for handle in handles:
            # Account caching uses lowercase-preserved handle
            matched = [h for h in cached_handles if h.lower() == handle.lower()]
            if matched:
                # Count lines to show volume
                count = sum(1 for _ in open(settings.X_RAW_DIR / f"{matched[0]}.jsonl"))
                click.secho(f"  ✓ @{handle}  ({count} tweets)", fg="green")
            else:
                click.secho(f"  ✗ @{handle}  (not collected)", fg="yellow")

    click.echo("\nSearches:")
    for term in SEARCH_TERMS:
        if term in cached_searches:
            click.secho(f"  ✓ '{term}'", fg="green")
        else:
            click.secho(f"  ✗ '{term}'", fg="yellow")

    # ── Truth Social ─────────────────────────────────────────────
    click.echo("\n=== Truth Social ===")
    ts_files = list(settings.TRUTH_SOCIAL_RAW_DIR.glob("*.jsonl"))
    ts_handle_files = {f.stem for f in ts_files if not f.stem.startswith("replies_")}
    ts_reply_files = {f.stem.removeprefix("replies_")
                      for f in ts_files if f.stem.startswith("replies_")}

    for tier, handles in TRUTH_SOCIAL_ACCOUNTS.items():
        click.echo(f"\n{tier}:")
        for handle in handles:
            if handle in ts_handle_files:
                count = sum(1 for _ in open(settings.TRUTH_SOCIAL_RAW_DIR / f"{handle}.jsonl"))
                click.secho(f"  ✓ @{handle}  ({count} posts)", fg="green")
            else:
                click.secho(f"  ✗ @{handle}  (not collected)", fg="yellow")

    # Tracked-post replies (for the NYT-style audience analysis)
    from config.tracked_posts import TRACKED_POSTS
    click.echo("\nTracked-post replies:")
    for tp in TRACKED_POSTS:
        if tp.slug in ts_reply_files:
            count = sum(1 for _ in open(
                settings.TRUTH_SOCIAL_RAW_DIR / f"replies_{tp.slug}.jsonl"
            ))
            click.secho(f"  ✓ {tp.slug:20s}  ({count} replies)", fg="green")
        else:
            click.secho(f"  ✗ {tp.slug:20s}  (not collected)", fg="yellow")

    click.echo("\n=== Analysis status ===")
    if settings.SENTIMENT_OUTPUT.exists():
        size_kb = settings.SENTIMENT_OUTPUT.stat().st_size / 1024
        click.secho(f"  ✓ broadcaster: {settings.SENTIMENT_OUTPUT} ({size_kb:.0f} KB)",
                    fg="green")
    else:
        click.secho("  ✗ broadcaster: no scored data", fg="yellow")

    if settings.REPLY_SENTIMENT_OUTPUT.exists():
        size_kb = settings.REPLY_SENTIMENT_OUTPUT.stat().st_size / 1024
        click.secho(f"  ✓ replies:     {settings.REPLY_SENTIMENT_OUTPUT} ({size_kb:.0f} KB)",
                    fg="green")
    else:
        click.secho("  ✗ replies:     no scored data", fg="yellow")

    fig_count = len(list(settings.FIGURES_DIR.glob("*.png")))
    click.echo(f"\n=== Figures: {fig_count} PNG files in {settings.FIGURES_DIR} ===")


# ── run-all ─────────────────────────────────────────────────────────

@main.command()
@click.option("--llm", is_flag=True)
@click.option("--force", is_flag=True)
@click.pass_context
def run_all(ctx, llm: bool, force: bool):
    """Full pipeline: collect → analyze → visualize → summary."""
    ctx.invoke(collect, force=force, no_search=False)
    ctx.invoke(analyze, llm=llm, no_transformer=False)
    ctx.invoke(visualize)
    ctx.invoke(summary, score="score_vader")


if __name__ == "__main__":
    main()
