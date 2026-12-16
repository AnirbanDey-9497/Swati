#!/bin/bash
# Run once on the Zaratan LOGIN node, from the zaratan/ folder. It submits no
# jobs and uses no SU. It saves dated records of every job you ran for this
# project, so the measurements can be traced to real cluster runs.
#
#   bash collect_evidence.sh
#
# Output: evidence/ (copy it back into the project next to results/).
set -u
OUT=evidence
mkdir -p "$OUT"

echo "== 1) Slurm accounting records for your jobs since Nov 1, 2026"
sacct -u "$USER" -S 2026-11-01 -X \
  --format=JobID,JobName%22,Partition%10,AllocTRES%45,Submit,Start,End,Elapsed,State%12,NodeList%14 \
  | tee "$OUT/sacct_jobs.txt"

echo "== 2) Same records in machine-readable form"
sacct -u "$USER" -S 2026-11-01 -X -P \
  --format=JobID,JobName,Partition,AllocTRES,Submit,Start,End,Elapsed,State,NodeList \
  > "$OUT/sacct_jobs.csv"

echo "== 3) Job logs and result files, with modification times and SHA-256 hashes"
ls -l --time-style=full-iso swati_*.log results/*/* 2>/dev/null | tee "$OUT/files.txt"
sha256sum swati_*.log results/*/* 2>/dev/null | tee "$OUT/sha256.txt"

echo "== 4) Copies of the job logs"
cp swati_*.log "$OUT/" 2>/dev/null || echo "(no swati_*.log files found here)"

echo "== 5) Allocation usage at collection time"
(sbalance 2>/dev/null || true) > "$OUT/allocation.txt"

date -Iseconds > "$OUT/collected_at.txt"
echo "== done: copy the '$OUT' folder back into swati/zaratan/"
