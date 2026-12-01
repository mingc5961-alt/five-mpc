"""Assign aircraft to the two registered scenes, independently of the motion RNG."""
import argparse
import hashlib
import json
import random
from collections import Counter


SCENES = ("all_regular", "mixed_balanced")
REGULAR = ("regular_stable", "regular_variable", "regular_disrupted")
MOTION_TYPES = ((0,), (1, 2), (3, 4))


def composition_rng(seed, stream):
    key = f"dual-window-two-scenes-v2/{seed}/{stream}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def motion_counts(total, types, odd_recipient):
    if len(types) == 1:
        return [total]
    counts = [total // 2, total // 2]
    counts[odd_recipient] += total % 2
    return counts


def assign(seed, block_index, scene):
    """Return UID-sorted scenario metadata. Keep labels outside the model inputs."""
    if scene not in SCENES or block_index < 0:
        raise ValueError("Use a registered scene and a nonnegative frozen block index")

    order = list(range(16))
    composition_rng(seed, "aircraft-order").shuffle(order)
    rows = []
    offset = 0
    for i, (stratum, types) in enumerate(zip(REGULAR, MOTION_TYPES, strict=True)):
        size = 6 if i == block_index % 3 else 5
        kept = 2 if i == (block_index + 2) % 3 else 3
        # Alternate the subtype receiving the extra aircraft when a count is odd.
        odd_recipient = (block_index // 3 + i) % 2
        sizes = motion_counts(size, types, odd_recipient)
        kept_sizes = motion_counts(kept, types, odd_recipient)
        for motion, count, keep in zip(types, sizes, kept_sizes, strict=True):
            group = order[offset:offset + count]
            offset += count
            survivors = set(composition_rng(seed, f"mixed-retain-{motion}").sample(group, keep))
            for uid in group:
                regular = scene == "all_regular" or uid in survivors
                rows.append(dict(uid=uid, stratum=stratum if regular else "random",
                                 motion_type=motion if regular else 5))
    return sorted(rows, key=lambda row: row["uid"])


def verify():
    stratum_totals = {scene: Counter() for scene in SCENES}
    motion_totals = {scene: Counter() for scene in SCENES}
    for i in range(48):
        seed = 10000 + i  # Composition self-test only, independent of physical motion.
        full = assign(seed, i, "all_regular")
        mixed = assign(seed, i, "mixed_balanced")
        for scene, rows in zip(SCENES, (full, mixed), strict=True):
            assert rows == assign(seed, i, scene)
            assert [r["uid"] for r in rows] == list(range(16))
            counts = Counter(r["stratum"] for r in rows)
            stratum_totals[scene].update(counts)
            motion_totals[scene].update(r["motion_type"] for r in rows)
            if scene == "all_regular":
                assert sorted(counts.values()) == [5, 5, 6] and set(counts) == set(REGULAR)
            else:
                assert counts["random"] == 8
                assert sorted(counts[s] for s in REGULAR) == [2, 3, 3]
        for a, b in zip(full, mixed, strict=True):
            assert b == a or (b["stratum"] == "random" and b["motion_type"] == 5)

    assert stratum_totals["all_regular"] == {s: 256 for s in REGULAR}
    assert stratum_totals["mixed_balanced"] == {**{s: 128 for s in REGULAR}, "random": 384}
    assert motion_totals["all_regular"] == {0: 256, 1: 128, 2: 128, 3: 128, 4: 128}
    assert motion_totals["mixed_balanced"] == {0: 128, 1: 64, 2: 64, 3: 64, 4: 64, 5: 384}
    print(json.dumps(stratum_totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--index", type=int)
    parser.add_argument("--scene", choices=SCENES)
    args = parser.parse_args()
    if args.self_test:
        verify()
    else:
        if args.seed is None or args.index is None or args.scene is None:
            parser.error("Supply --seed, --index and --scene, or use --self-test")
        print(json.dumps(assign(args.seed, args.index, args.scene)))
