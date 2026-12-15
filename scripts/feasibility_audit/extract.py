"""One read-only pass over drafts.sqlite into compact memmaps for the feasibility audit.

Run with PYTHONHASHSEED=0 so player hashes are stable across processes.
"""
import json
import os
import sqlite3
import sys
import time

import numpy as np

assert os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0"

DB = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
n_max = conn.execute("SELECT MAX(rowid) FROM matches").fetchone()[0]
N = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
if LIMIT: N = LIMIT
print("rows", N, "max rowid", n_max, flush=True)

def mm(name, dtype, shape):
    return np.lib.format.open_memmap(f"{OUT}/{name}.npy", mode="w+", dtype=dtype, shape=shape)

champ = mm("champ", np.uint8, (N, 10))
bans = mm("bans", np.uint8, (N, 20))
pid = mm("pid", np.uint32, (N, 10))
t = mm("t", np.int32, (N,))
tcol = mm("collected_at", np.int32, (N,))
dur = mm("dur", np.int16, (N,))
win = mm("win", np.int8, (N,))
ndp = mm("ndp", np.int8, (N,))
nem = mm("nem", np.int8, (N,))
cf = mm("cf", np.int8, (N,))
patch = mm("patch", np.uint8, (N,))
plat = mm("plat", np.uint8, (N,))
rowid = mm("rowid", np.int32, (N,))
nban = mm("nban", np.int8, (N, 2))

lut = np.full(4096, 255, dtype=np.uint8)
champ_names = {}
patches, plats, versions = {}, {}, {}
bad = {"dup_puuid_in_game": 0, "dup_champ_in_game": 0, "banned_and_picked": 0, "ban_len_not5": 0}

def cidx(cid):
    if lut[cid] == 255:
        lut[cid] = len(champ_names)
        champ_names[int(lut[cid])] = (int(cid), None)
    return lut[cid]

cols = ("rowid, platform, game_creation, game_version, patch, game_duration, "
        + ", ".join(f"{s}_{r}_id" for s in ("blue", "red") for r in ("top", "jg", "mid", "adc", "sup"))
        + ", " + ", ".join(f"{s}_{r}" for s in ("blue", "red") for r in ("top", "jg", "mid", "adc", "sup"))
        + ", blue_win, blue_bans, red_bans, puuids, n_diamond_plus, n_emerald, crawled_from, collected_at")
cur = conn.execute(f"SELECT {cols} FROM matches ORDER BY rowid" + (f" LIMIT {LIMIT}" if LIMIT else ""))
i = 0
t0 = time.time()
CH = 100_000
while True:
    rows = cur.fetchmany(CH)
    if not rows:
        break
    n = len(rows)
    sl = slice(i, i + n)
    ids = np.array([r[6:16] for r in rows], dtype=np.int32)
    for cid in np.unique(ids):
        if lut[cid] == 255:
            k = cidx(cid)
            j = np.argwhere(ids == cid)[0]
            champ_names[int(k)] = (int(cid), rows[j[0]][16 + j[1]])
    champ[sl] = lut[ids]
    rowid[sl] = [r[0] for r in rows]
    plat[sl] = [plats.setdefault(r[1], len(plats)) for r in rows]
    t[sl] = [r[2] for r in rows]
    patch[sl] = [patches.setdefault(r[4], len(patches)) for r in rows]
    dur[sl] = [r[5] for r in rows]
    win[sl] = [r[26] for r in rows]
    ndp[sl] = [r[30] for r in rows]
    nem[sl] = [-1 if r[31] is None else r[31] for r in rows]
    cf[sl] = [1 if r[32] == "emerald" else 0 for r in rows]
    tcol[sl] = [r[33] for r in rows]
    b = np.full((n, 20), 255, dtype=np.uint8)
    nb = np.zeros((n, 2), dtype=np.int8)
    p = np.zeros((n, 10), dtype=np.uint32)
    for k, r in enumerate(rows):
        versions[r[3]] = versions.get(r[3], 0) + 1
        bb, rb = json.loads(r[27]), json.loads(r[28])
        if len(bb) != 5 or len(rb) != 5:
            bad["ban_len_not5"] += 1
        nb[k] = (len(bb), len(rb))
        allb = [x for x in bb + rb if x > 0]
        for j, x in enumerate(bb[:5] + [-1] * (5 - len(bb[:5])) + rb[:5] + [-1] * (5 - len(rb[:5]))):
            if x > 0:
                b[k, j] = cidx(x)
        pu = r[29].split('"')[1::2]
        if len(set(pu)) != 10:
            bad["dup_puuid_in_game"] += 1
        p[k] = [hash(x) & 0xFFFFFFFF for x in pu]
        if len(set(r[6:16])) != 10:
            bad["dup_champ_in_game"] += 1
        if set(allb) & set(r[6:16]):
            bad["banned_and_picked"] += 1
    bans[sl] = b
    nban[sl] = nb
    pid[sl] = p
    i += n
    if (i // CH) % 10 == 0:
        print(f"{i:,} rows {time.time()-t0:.0f}s", flush=True)

assert i == N, (i, N)
for a in (champ, bans, pid, t, tcol, dur, win, ndp, nem, cf, patch, plat, rowid, nban):
    a.flush()

crawled = conn.execute("SELECT platform, puuid, found FROM progress").fetchall()
np.save(f"{OUT}/crawled_pid.npy", np.unique(np.array([hash(r[1]) & 0xFFFFFFFF for r in crawled], dtype=np.uint32)))
roster = conn.execute("SELECT puuid, tier FROM roster").fetchall()
tiers = sorted({r[1] for r in roster})
np.save(f"{OUT}/roster_pid.npy", np.array([hash(r[0]) & 0xFFFFFFFF for r in roster], dtype=np.uint32))
np.save(f"{OUT}/roster_tier.npy", np.array([tiers.index(r[1]) for r in roster], dtype=np.uint8))

ban_names = {}
with open(f"{OUT}/meta.json", "w") as f:
    json.dump({"N": N, "champ_names": champ_names, "patches": patches, "plats": plats,
               "versions": versions, "bad": bad, "tiers": tiers, "seconds": time.time() - t0}, f, indent=1)
print("done", bad, time.time() - t0, flush=True)
