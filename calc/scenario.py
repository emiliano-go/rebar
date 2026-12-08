"""A business scenario with four tables, at whatever size a test needs.

More than one table is only interesting if the tables disagree about what they
can answer, so they do. One holds the ledger, with clients and costs. One holds
marketing, with ad spend and attributed revenue and no clients. One holds the
client list and no money. One holds refunds in a column the catalogue does not
read, so it can be named and still not be usable.

Two of them can answer a per-campaign revenue question, which is the ambiguity
the match has to refuse: the same words over two tables are two different
numbers.

The numbers are generated from a seed, so the scenario is a shape and not a
client's books. ``rows`` sets the size of the ledger; the other tables are
spread around it.
"""

import csv
import datetime
import os
import random

CLIENTS = ("acme", "bolt", "cove", "delta", "ember", "flux")
CAMPAIGNS = ("search", "social", "display")
REGIONS = ("north", "south", "east", "west")


def _day(year, step, steps):
    """A date inside the year, spread evenly over the table's rows."""
    return (datetime.date(year, 1, 1)
            + datetime.timedelta(days=(step * 364) // max(1, steps)))


def write(directory, rows=400, seed=11, year=2026):
    """Four tables in one directory, and what each came out holding."""
    os.makedirs(directory, exist_ok=True)
    rnd = random.Random(seed)
    counts = {}

    with open(os.path.join(directory, "sales.csv"), "w", newline="",
              encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["date", "client", "campaign", "gains", "expenses"])
        for step in range(rows):
            client = CLIENTS[step % len(CLIENTS)]
            campaign = CAMPAIGNS[(step // len(CLIENTS)) % len(CAMPAIGNS)]
            units = rnd.randint(1, 40)
            gains = units * rnd.choice((12, 19, 24, 31))
            expenses = round(gains * rnd.uniform(0.45, 0.85), 2)
            out.writerow([_day(year, step, rows).isoformat(), client, campaign,
                          "%.2f" % gains, "%.2f" % expenses])
    counts["sales"] = rows

    with open(os.path.join(directory, "marketing.csv"), "w", newline="",
              encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["date", "campaign", "spend", "gains"])
        seen = max(1, rows // 2)
        for step in range(seen):
            campaign = CAMPAIGNS[step % len(CAMPAIGNS)]
            spend = round(rnd.uniform(40, 400), 2)
            gains = round(spend * rnd.uniform(1.5, 6.5), 2)
            out.writerow([_day(year, step, seen).isoformat(), campaign,
                          "%.2f" % spend, "%.2f" % gains])
    counts["marketing"] = seen

    with open(os.path.join(directory, "clients.csv"), "w", newline="",
              encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["client", "region", "signup_date"])
        for step, client in enumerate(CLIENTS):
            out.writerow([client, REGIONS[step % len(REGIONS)],
                          "%d-0%d-1%d" % (year - 1, 1 + step % 9, step % 9)])
    counts["clients"] = len(CLIENTS)

    with open(os.path.join(directory, "refunds.csv"), "w", newline="",
              encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["date", "client", "refund_amount", "reason"])
        seen = max(1, rows // 8)
        for step in range(seen):
            out.writerow([_day(year, step, seen).isoformat(),
                          CLIENTS[step % len(CLIENTS)],
                          "%.2f" % round(rnd.uniform(5, 90), 2),
                          rnd.choice(("damaged", "late", "wrong item"))])
    counts["refunds"] = seen

    return counts


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="write the four-table scenario")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--year", type=int, default=2026)
    a = ap.parse_args(argv)
    counts = write(a.out, rows=a.rows, seed=a.seed, year=a.year)
    for name in sorted(counts):
        print("%-10s %8s rows" % (name, "{:,}".format(counts[name])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
