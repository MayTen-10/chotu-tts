#!/usr/bin/env python
r"""Synthesize one sample from Burmese stage checkpoints using manifest phoneme_ids.
Usage:
    uv run python scripts/sample_burmese.py ^
        --manifest D:\chotu-tts\utils\out\burmese\manifest_with_feats.jsonl ^
        --s1 utils\runs\burmese_s1\checkpoints\v03_s1_latest.pt ^
        --s2 utils\runs\burmese_s2\checkpoints\v03_s2_latest.pt ^
        --s3 utils\runs\burmese_s3_smoke\checkpoints\v03_s3_latest.pt ^
        --out-dir utils\runs\burmese_s3_smoke\samples
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder


def _load_predictor(path: Path) -> ChotuV03Predictor:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("model_config") or ck.get("predictor_config") or {}
    sd = ck.get("model_state_dict") or ck.get("predictor_state_dict")
    if sd is None:
        raise KeyError(f"{path}: no model_state_dict/predictor_state_dict")
    model = ChotuV03Predictor(cfg)
    model.load_state_dict(sd)
    return model.eval()


def _load_vocoder(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    voc = ChotuV03Vocoder(ck.get("vocoder_config") or {})
    voc.load_state_dict(ck["vocoder_state_dict"])
    spk_emb = None
    if ck.get("spk_emb_state_dict"):
        w = ck["spk_emb_state_dict"]["weight"]
        spk_emb = torch.nn.Embedding(w.shape[0], w.shape[1])
        spk_emb.load_state_dict(ck["spk_emb_state_dict"])
        spk_emb.eval()
    return voc.eval(), spk_emb


def _load_sample_ids(manifest_path: Path, index: int = 0) -> tuple[list[int], int]:
    with manifest_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == index:
                item = json.loads(line)
                ids = item.get("phoneme_ids") or item.get("token_ids") or item.get("ids")
                if not ids:
                    raise KeyError(f"Line {index} has no phoneme_ids/token_ids/ids. Keys: {list(item.keys())}")
                spk_id = int(item.get("spk_id") or item.get("speaker_id") or 0)
                text = item.get("text", "")
                if text:
                    print(f"[sample text] {text}")
                return ids, spk_id
    raise IndexError(f"Index {index} out of range in {manifest_path}")


def _synth(pred, voc, spk_emb, use_voice_table: bool, token_ids: list[int], spk_id: int) -> torch.Tensor:
    ids = torch.tensor(token_ids, dtype=torch.long)[None]
    spk = torch.tensor([spk_id], dtype=torch.long)
    with torch.inference_mode():
        enc, log_dur = pred.encode_phonemes(ids, spk)
        durs = torch.round(torch.exp(log_dur)).clamp(min=1).long()[0]
        exp_enc, pos = pred.build_expansion_single(enc, durs)
        dec_spk = pred.get_dec_spk(spk) if use_voice_table or spk_emb is None else spk_emb(spk)
        lf0, voi, mcep, bap, lat, energy = pred.decode_frames_voice(exp_enc, pos, dec_spk)
        return voc(lf0, voi, mcep, bap, lat, energy, dec_spk)[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Path to manifest_with_feats.jsonl")
    ap.add_argument("--index", type=int, default=0, help="Line index in manifest to synthesize")
    ap.add_argument("--s1", default=None, help="Path to v03_s1_latest.pt")
    ap.add_argument("--s2", default=None, help="Path to v03_s2_latest.pt")
    ap.add_argument("--s3", required=True, help="Path to v03_s3_latest.pt")
    ap.add_argument("--out-dir", default="utils/runs/burmese_samples")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    token_ids, spk_id = _load_sample_ids(Path(args.manifest), args.index)

    ck = {
        "s1": Path(args.s1) if args.s1 else None,
        "s2": Path(args.s2) if args.s2 else None,
        "s3": Path(args.s3),
    }
    jobs = [
        ("s1_duration", "s1", "s3", False),
        ("s2_decoder", "s2", "s3", False),
        ("s3_e2e", "s3", "s3", True),
    ]

    preds: dict[str, ChotuV03Predictor] = {}
    vocs: dict[str, tuple] = {}
    for name, p, v, use_vt in jobs:
        if ck[p] is None or not ck[p].exists() or ck[v] is None or not ck[v].exists():
            print(f"[skip] {name}: checkpoint not provided or missing")
            continue
        if p not in preds:
            preds[p] = _load_predictor(ck[p])
        if v not in vocs:
            vocs[v] = _load_vocoder(ck[v])
        voc, spk_emb = vocs[v]
        wav = _synth(preds[p], voc, spk_emb, use_vt, token_ids, spk_id)
        path = out / f"{name}.wav"
        sf.write(str(path), wav.numpy(), 24000)
        print(f"[ok] {name}: {len(wav) / 24000:.2f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())