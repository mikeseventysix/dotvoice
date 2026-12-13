"""Label the speaker's wake clips (wake-audio/, pulled by pull.sh) for checking
and retraining the wake model.

    python label.py [DIR] [--auto]

A wake whose call recognized words is labelled "wake" without asking. Every
other clip (a wake with no words after it, a near miss) plays through afplay,
raised to a normal loudness, and waits for a key: y = the wake word was said, n = it was not, r = replay,
s = skip, q = quit (the same keys on the Russian layout work too; anything
else asks again). --auto only applies the automatic labels.
Labels are kept in DIR/labels.json as {"<clip>.wav": "wake" | "not"}.
"""
import datetime as dt
import json
import os
import subprocess
import sys

args = sys.argv[1:]
auto_only = "--auto" in args
args = [a for a in args if a != "--auto"]
D = args[0] if args else os.path.join(
    os.environ.get("WAKE_DATA", os.path.expanduser("~/Work/dot2-wake-data")), "live")
LABELS = os.path.join(D, "labels.json")


def load(name):
    try:
        with open(os.path.join(D, name), encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    except FileNotFoundError:
        return []


rows, journal = load("wakes.jsonl"), load("journal.jsonl")
try:
    labels = json.load(open(LABELS, encoding="utf-8"))
except FileNotFoundError:
    labels = {}


def save():
    tmp = LABELS + ".tmp"
    json.dump(labels, open(tmp, "w", encoding="utf-8"), indent=0, sort_keys=True)
    os.replace(tmp, LABELS)


def play_loud(p):
    """Play the clip raised to a peak of 70 % of full scale: the processed stream
    the model hears is quiet (around -50 dBFS) and barely audible as it is."""
    import array, tempfile, wave
    with wave.open(p) as w:
        params, pcm = w.getparams(), array.array("h", w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    peak = max((abs(v) for v in pcm), default=0)
    g = min(23000 / peak, 100.0) if peak else 1.0
    out = array.array("h", (max(-32768, min(32767, int(v * g))) for v in pcm))
    if sys.byteorder == "big":
        out.byteswap()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    try:
        with wave.open(tmp, "wb") as w:
            w.setparams(params)
            w.writeframes(out.tobytes())
        subprocess.run(["afplay", tmp])
    finally:
        os.remove(tmp)


def heard_after(at):
    """What the first phrase within 20 s after `at` recognized, "" if nothing."""
    e = next((e for e in journal if at <= e["at"] <= at + 20_000), None)
    if not e or e.get("route") in ("empty", "short"):
        return ""
    return e.get("heard", "")


wakes = [w for w in rows if w.get("action") not in ("clip", "near")]
todo = []
for c in rows:
    if c.get("action") not in ("clip", "near") or c["clip"] in labels:
        continue
    if not os.path.exists(os.path.join(D, "wake-audio", c["clip"])):
        continue
    said = ""
    if c["action"] == "clip":
        w = min(wakes, key=lambda w: abs(w["at"] - c["at"]), default=None)
        if w and abs(w["at"] - c["at"]) <= 1500 and w.get("action") == "call":
            said = heard_after(w["at"])
    if said:
        labels[c["clip"]] = "wake"
    else:
        todo.append(c)
save()
print(f"labels: {len(labels)}; to listen to: {len(todo)}")
if auto_only or not todo:
    sys.exit(0)

print("y = the wake word was said, n = it was not, r = replay, s = skip, q = quit")
for c in todo:
    p = os.path.join(D, "wake-audio", c["clip"])
    when = dt.datetime.fromtimestamp(c["at"] / 1000).strftime("%m-%d %H:%M:%S")
    kind = "wake" if c["action"] == "clip" else "near miss"
    own = ", over own sound" if c.get("barge") else ""
    print(f"\n{when}  {kind} {c['score']:.3f}{own}  {c['clip']}")
    play = True
    while True:
        if play:
            play_loud(p)
        # The same keys on the Russian layout: н т к ы й.
        k = input("> ").strip().lower()[:1]
        k = {"н": "y", "т": "n", "к": "r", "ы": "s", "й": "q"}.get(k, k)
        play = k == "r"
        if k in ("y", "n", "s", "q"):
            break
        if k != "r":
            print("y / n / r / s / q")
    if k == "q":
        break
    if k in ("y", "n"):
        labels[c["clip"]] = "wake" if k == "y" else "not"
        save()
print(f"labels: {len(labels)}")
