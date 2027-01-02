"""Build a train-ready manifest from metadata.jsonl (and optional alignment.jsonl).

Usage:
  python data/build_manifest.py --meta out/burmese/metadata.jsonl --out out/burmese/manifest.jsonl
  python data/build_manifest.py --meta out/burmese/metadata.jsonl --align out/burmese/alignment.jsonl --out out/burmese/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_alignment_map(align_path: Path | None) -> dict[str, dict]:
    if not align_path:
        return {}
    if not align_path.exists():
        raise SystemExit(f"Alignment file not found: {align_path}")

    mapping: dict[str, dict] = {}
    with align_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = row.get("id")
            if item_id:
                mapping[str(item_id)] = row
    return mapping


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="Input metadata.jsonl")
    ap.add_argument("--out", required=True, help="Output manifest.jsonl")
    ap.add_argument(
        "--align",
        default=None,
        help="Optional alignment.jsonl (from align_kokoro_durations.py) to merge durations/pred_dur",
    )
    ap.add_argument(
        "--require-ids",
        action="store_true",
        help="Fail if any row is missing non-empty phoneme ids",
    )
    ap.add_argument(
        "--drop-dry-run",
        action="store_true",
        help="Skip rows where dry_run is true or audio_path is missing",
    )
    args = ap.parse_args(argv)

    meta_path = Path(args.meta)
    out_path = Path(args.out)
    align_path = Path(args.align) if args.align else None
    align_map = _load_alignment_map(align_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    skipped_dry = 0
    missing_ids = 0

    with meta_path.open("r", encoding="utf-8") as inp, out_path.open("w", encoding="utf-8") as out:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = str(row["id"])
            aligned = align_map.get(item_id, {})

            wav = row.get("wav") or row.get("audio_path") or aligned.get("audio_path")
            dry_run = bool(row.get("dry_run", aligned.get("dry_run", not wav)))
            if args.drop_dry_run and (dry_run or not wav):
                skipped_dry += 1
                continue

            raw_ids = row.get("ids")
            if raw_ids is None:
                raw_ids = aligned.get("ids")
            ids = [int(x) for x in raw_ids] if isinstance(raw_ids, list) and len(raw_ids) > 0 else None
            if ids is None:
                missing_ids += 1
                if args.require_ids:
                    raise SystemExit(f"Missing ids for row id={item_id}")

            phonemes = row.get("phonemes") if row.get("phonemes") is not None else aligned.get("phonemes")
            durations = row.get("durations") if row.get("durations") is not None else aligned.get("durations")
            pred_dur = row.get("pred_dur") if row.get("pred_dur") is not None else aligned.get("pred_dur")
            duration_s = row.get("duration_s") if row.get("duration_s") is not None else aligned.get("duration_s")

            manifest = {
                "id": item_id,
                "voice_code": row.get("voice_code"),
                "spk_id": int(row.get("spk_id", 0)),
                "text": row["text"],
                "audio_path": wav,
                "dry_run": dry_run,
                "duration_s": duration_s,
                "sample_rate": row.get("sample_rate", 24000),
                "voice": row.get("voice"),
                "lang_code": row.get("lang_code", "my"),
                "phonemes": phonemes,
                "ids": ids,
                "durations": durations,
                "pred_dur": pred_dur,
            }
            out.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            n += 1

    print(
        f"[ok] wrote {n} rows -> {out_path} "
        f"(skipped_dry_run={skipped_dry}, missing_ids={missing_ids})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())