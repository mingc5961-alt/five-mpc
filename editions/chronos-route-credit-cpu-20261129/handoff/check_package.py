"""Validate the research handoff and optionally print logical E2 jobs as TSV."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SHA_FILE = ROOT / "SHA256SUMS"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_files():
    expected = {
        "MODULE_DESIGN.md", "EXPERIMENTS.md", "SERVER_PROMPT.txt",
        "protocol.json", "catalog.tsv", "check_package.py",
    }
    listed = set()
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", maxsplit=1)
        require(name in expected and name not in listed, "Invalid SHA entry: " + name)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        require(actual == digest, "SHA mismatch: " + name)
        listed.add(name)
    require(listed == expected, "Missing SHA entries")


def get_jobs(protocol):
    pairs = protocol["splits"]["new_confirmation_seed_pairs"]
    for pair_index in range(pairs):
        for cohort in protocol["scene"]["cohorts"]:
            for arm in protocol["e2"]["arms"]:
                for policy_seed in arm["seeds"]:
                    yield pair_index, cohort, arm["id"], policy_seed


def validate_protocol(p, catalog, jobs):
    scene = p["scene"]
    require(scene["init_paid"] + scene["selectable"] == scene["paid_total"] == 849,
            "Invalid calendar size")
    require(scene["paid_total"] * scene["fix_microseconds"] == 2631900,
            "Invalid paid airtime")
    require(set(scene["cohorts"]) == {"R16", "M8"}, "Invalid scene set")
    require(all(sum(v) == scene["users"] for v in scene["cohorts"].values()),
            "Invalid scene composition")
    require(scene["cohorts"]["R16"][:5] == [2*n for n in scene["cohorts"]["M8"][:5]],
            "Unbalanced regular-flight subtypes")
    bank = p["bank"]
    flights = bank["main_regular_templates"] * bank["sorties_per_template"] + bank["main_random_sorties"]
    require(flights == bank["nested_flights"][-1] == 16384, "Invalid main archive size")
    arms = p["e2"]["arms"]
    require(len(arms) == len({arm["id"] for arm in arms}) == 14, "Invalid E2 arms")
    require(sum(len(arm["seeds"]) for arm in arms) == 16, "Invalid seed expansion")
    require(set(p["e1"]["arms"]) == {"A","AW","E","EP","EW","EPW"}, "Invalid E1 arms")
    require(len(jobs) == len(set(jobs)) == p["e2"]["endpoint_main_expected"] == 1536,
            "Invalid E2 confirmation queue")
    require(len(catalog) == len({row["ID"] for row in catalog}) == 36, "Invalid catalog")
    require(all(all(row.values()) for row in catalog), "Empty catalog entry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", action="store_true",
                        help="Print logical confirmation jobs; pair_index is not a simulator seed")
    args = parser.parse_args()
    validate_files()
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    with (ROOT / "catalog.tsv").open(encoding="utf-8", newline="") as file:
        catalog = list(csv.DictReader(file, delimiter="\t"))
    jobs = list(get_jobs(protocol))
    validate_protocol(protocol, catalog, jobs)
    if args.queue:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(("pair_index", "cohort", "arm", "policy_seed"))
        writer.writerows(jobs)
    else:
        print(f"PASS: 36 catalog entries; 6 E1 core arms; 14 E2 policies; {len(jobs)} logical endpoints.")
        print("Pair indices are placeholders. The server freezes actual seeds and checks physical receipts.")


if __name__ == "__main__":
    main()
