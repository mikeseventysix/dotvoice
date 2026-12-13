#!/bin/sh
# Pull the speaker's wake log and phrase journal into $WAKE_DATA/live/ on this computer.
#   tools/wake/pull.sh            copy what is new, then print the report (report.py)
#   tools/wake/pull.sh --no-report
# On the speaker the files are capped (wakes.jsonl ~1 MB, journal.jsonl and audio
# by [journal] max_entries / keep_audio); here they only grow, so the history stays.
#   live/wakes.jsonl    every wake: score, threshold, noise floor, over own sound, what happened
#   live/journal.jsonl  every phrase after a wake: what was heard, route, reply
#   live/audio/<id>.wav the phrase audio (16 kHz mono), named by the journal id
#   live/wake-audio/<at>.wav  2.5 s around each wake and near miss ([edge] wake_clips,
#                       dot2 firmware): what the wake model heard
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
. "$ROOT/tools/lib.sh"
need_echo
STATE=${STATE:-/data/dotvoice}
D=${WAKE_DATA:-$HOME/Work/dot2-wake-data}/live
mkdir -p "$D/audio" "$D/wake-audio"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/dv-pull.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

for f in wakes.jsonl journal.jsonl; do
  remote "cat $STATE/$f 2>/dev/null" > "$TMP/$f" || true
  # Union with what we already have: same line = same record; sorted by time.
  python3 - "$D/$f" "$TMP/$f" <<'EOF'
import json, sys
out, new = sys.argv[1], sys.argv[2]
seen, rows = set(), []
for p in (out, new):
    try:
        lines = open(p, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        continue
    for l in lines:
        l = l.strip()
        if not l or l in seen:
            continue
        try:
            at = json.loads(l).get("at", 0)
        except ValueError:
            continue
        seen.add(l)
        rows.append((at, l))
rows.sort(key=lambda r: r[0])
open(out, "w", encoding="utf-8").write("".join(l + "\n" for _, l in rows))
print(f"{out.rsplit('/', 1)[-1]}: {len(rows)}")
EOF
done

# Copy the .wav files of the speaker's $STATE/$1 that $D/$2 does not have yet.
pull_wavs() {
  ls "$D/$2" 2>/dev/null | sort > "$TMP/have"
  want=$(remote "ls $STATE/$1 2>/dev/null" | quiet | grep '\.wav$' | sort | comm -23 - "$TMP/have" | tr '\n' ' ')
  if [ -n "$want" ]; then
    remote "cd $STATE/$1 && tar -cf - $want" | tar -xf - -C "$D/$2"
  fi
  echo "$2: $(ls "$D/$2" | wc -l | tr -d ' ') files ($(printf '%s' "$want" | wc -w | tr -d ' ') new)"
}
pull_wavs journal-audio audio
pull_wavs wake-audio wake-audio

[ "${1:-}" = --no-report ] || python3 "$ROOT/tools/wake/report.py" "$D"
