# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Dataset preparation: raw downloads -> 16 kHz mono audio + manifests (optio/data/manifest.py).

    optio-prepare DATASET [--root $OPTIO_DATA] [--raw RAW] [--workers 8]

Writes <root>/<name>/{train,val,test}.jsonl (evaluation-only sets: test.jsonl). RAW defaults to
<root>/<name>/raw, where scripts/download_data.sh puts each download; datasets that cannot be downloaded by
script (VoxCeleb1 dev audio, MELD, Common Voice) take the folder of your copy (see the README).
Splits and label texts are those of the paper. Splits we had to define ourselves are seeded and deterministic:
CochlScene val (10 % of the training recording users), NonSpeech7k val (10 % of training source recordings),
In-the-Wild (speaker-disjoint: 30 % of speakers test, 10 % val, 60 % train), PodSarc (episode-disjoint 80/10/10).

Datasets: cochlscene nsynth nonspeech7k meld cvgender clothoaqa voxceleb1 podsarc inthewild nisqa bvcc
          (training) and esc50 mmau mmsu mmar (evaluation only).
"""
import argparse
import ast
import csv
import io
import json
import os
import random
import re
import subprocess
import zipfile
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .manifest import resample_to_flac, write_manifest


# ------------------------------------------------------------------ CochlScene (Choice, 13 scenes)
COCHL_CLASSES = ["Bus", "Cafe", "Car", "CrowdedIndoor", "Elevator", "Kitchen", "Park",
           "ResidentialArea", "Restaurant", "Restroom", "Street", "Subway", "SubwayStation"]
COCHL_DESC = {
    "Bus": "inside a bus", "Cafe": "a cafe", "Car": "inside a car",
    "CrowdedIndoor": "a crowded indoor space", "Elevator": "inside an elevator",
    "Kitchen": "a kitchen", "Park": "a park", "ResidentialArea": "a residential area",
    "Restaurant": "a restaurant", "Restroom": "a restroom", "Street": "a street",
    "Subway": "inside a subway train", "SubwayStation": "a subway station",
}
COCHL_QUESTION = "In which acoustic scene was this audio recorded?"
COCHL_USER_RE = re.compile(r"_(user\d+)_")


def cochlscene(raw, out, workers=8, val_frac=0.1, seed=0):
    """CochlScene (Zenodo 7080122): 13 scenes; official Train/Test; val = 10 % of the Train recording users."""
    raw, out = Path(raw), Path(out)
    wavs = sorted(raw.rglob("*.wav"))
    print(f"found {len(wavs)} wav files under {raw}")
    items = []
    for w in wavs:
        cls = w.parent.name
        split = w.parent.parent.name.lower()
        if cls not in COCHL_CLASSES or split not in ("train", "val", "test"):
            continue
        m = COCHL_USER_RE.search(w.name)
        items.append(dict(src=str(w), cls=cls, split=split, user=m.group(1) if m else "na",
                          dst=str(out / "audio16k" / split / cls / (w.stem + ".flac"))))
    # user-disjoint val from train
    train_users = sorted({it["user"] for it in items if it["split"] == "train"})
    rng = random.Random(seed)
    val_users = set(rng.sample(train_users, max(1, int(len(train_users) * val_frac))))
    for it in items:
        if it["split"] == "train" and it["user"] in val_users:
            it["split"] = "val"

    bad = _resample_jobs([(it["src"], it["dst"]) for it in items], workers)

    cands = [COCHL_DESC[c] for c in COCHL_CLASSES]
    for split in ("train", "val", "test"):
        rows = [dict(id=Path(it["dst"]).stem, dataset="cochlscene", split=split, primitive="choice",
                     audio=[it["dst"]], question=COCHL_QUESTION, candidates=cands,
                     target=COCHL_CLASSES.index(it["cls"]), user=it["user"])
                for it in items if it["split"] == split and it["src"] not in bad]
        random.Random(seed + 1).shuffle(rows)  # mixed classes, so val/test subsets are representative
        write_manifest(rows, out / f"{split}.jsonl")
        print(split, len(rows))


# ------------------------------------------------------------------ NISQA (Score, 5 configurations)
NISQA_SPLITS = {"train": ["NISQA_TRAIN_SIM", "NISQA_TRAIN_LIVE"],
          "val": ["NISQA_VAL_SIM", "NISQA_VAL_LIVE"],
          "test": ["NISQA_TEST_FOR", "NISQA_TEST_P501", "NISQA_TEST_LIVETALK"]}
ACR = "0 = bad, 1 = poor, 2 = fair, 3 = good, 4 = excellent"
NISQA_CONFIGS = {  # name: (csv column, question, criteria)
    "overall": ("mos", "How would you rate the overall quality of the speech in this recording?", ACR),
    "noise": ("noi", "How would you rate this recording with respect to background noise?",
              "0 = very noisy, 4 = no noise at all"),
    "coloration": ("col", "How would you rate this recording with respect to coloration (unnatural or distorted voice timbre)?",
                   "0 = strongly colored, 4 = no coloration at all"),
    "discontinuity": ("dis", "How would you rate this recording with respect to discontinuity (interruptions, dropouts, glitches)?",
                      "0 = very discontinuous, 4 = fully continuous"),
    "loudness": ("loud", "How would you rate the loudness of the speech in this recording?",
                 "0 = far from optimal loudness, 4 = optimal loudness"),
}


def nisqa(raw, out, workers=8, seed=0):
    """NISQA Corpus (Zenodo 4728081): five Score configurations (overall MOS and four dimensions), K = 5."""
    raw, out = Path(raw), Path(out)
    if (raw / "NISQA_Corpus").is_dir():  # the folder of the extracted archive
        raw = raw / "NISQA_Corpus"
    rows = list(csv.DictReader(open(raw / "NISQA_corpus_file.csv")))
    split_of = {db: s for s, dbs in NISQA_SPLITS.items() for db in dbs}
    rows = [r for r in rows if r["db"] in split_of]
    jobs = [(str(raw / r["filepath_deg"]), str(out / "audio16k" / r["filepath_deg"]).replace(".wav", ".flac"))
            for r in rows]
    bad = _resample_jobs(jobs, workers)
    for cfg, (col, q, crit) in NISQA_CONFIGS.items():
        for split in NISQA_SPLITS:
            sel = [(r, dst) for r, (src, dst) in zip(rows, jobs) if split_of[r["db"]] == split and src not in bad]
            man = [dict(id=f"{Path(r['filename_deg']).stem}", dataset=f"nisqa_{cfg}", split=split,
                        subset=r["db"], primitive="score", audio=[dst], question=q, criteria=crit,
                        levels=5, score_range=[1.0, 5.0], target=float(r[col])) for r, dst in sel]
            random.Random(seed + 1).shuffle(man)
            write_manifest(man, out / cfg / f"{split}.jsonl")
            if split == "test":
                for db in NISQA_SPLITS["test"]:
                    write_manifest([m for m in man if m["subset"] == db], out / cfg / f"test_{db[11:].lower()}.jsonl")
            print(cfg, split, len(man))


# ------------------------------------------------------------------ Clotho-AQA (yes/no)
def clothoaqa(raw, out, workers=8, seed=0):
    """Clotho-AQA (Zenodo 6473207) yes/no questions: soft target = fraction of 3 annotators answering yes."""
    raw, out = Path(raw), Path(out)
    adir = raw / "audio" / "audio_files"
    groups = {}
    for split in ("train", "val", "test"):
        g = OrderedDict()
        for r in csv.DictReader(open(raw / f"clotho_aqa_{split}.csv", encoding="utf-8")):
            g.setdefault((r["file_name"], r["QuestionText"].strip()), []).append(r["answer"].strip().lower())
        groups[split] = {k: v for k, v in g.items() if all(a in ("yes", "no") for a in v)}
    files = sorted({f for g in groups.values() for f, _ in g})
    dst = {f: str(out / "audio16k" / (Path(f).stem + ".flac")) for f in files}
    bad = {Path(p).name for p in _resample_jobs([(str(adir / f), dst[f]) for f in files], workers)}
    for split, g in groups.items():
        rows = []
        for i, ((f, q), ans) in enumerate(g.items()):
            if f in bad:
                continue
            y = sum(a == "yes" for a in ans) / len(ans)
            rows.append(dict(id=f"{split}{i}", dataset="clothoaqa", split=split, primitive="noul",
                             audio=[dst[f]], question=q, true_meaning="the answer is yes",
                             target=y, votes=len(ans), unanimous=y in (0.0, 1.0)))
        random.Random(seed + 1).shuffle(rows)
        write_manifest(rows, out / f"{split}.jsonl")
        if split == "test":
            write_manifest([r for r in rows if r["unanimous"]], out / "test_unanimous.jsonl")
        print(split, len(rows), "unanimous", sum(r["unanimous"] for r in rows),
              "majority-yes", sum(r["target"] >= 0.5 for r in rows))


# ------------------------------------------------------------------ VoxCeleb1 (yes/no, two clips)
VOX_QUESTION = "Are these two recordings spoken by the same person?"
VOX_TRUE = "both recordings contain the voice of the same speaker"
VOX_MAX_S = 15.0  # crop each recording to bound the sequence length


def _vox_row(i, split, a, b, y):
    return dict(id=f"{split}{i}", dataset="voxceleb1", split=split, primitive="noul", audio=[a, b],
                question=VOX_QUESTION, true_meaning=VOX_TRUE, target=float(y), max_s=VOX_MAX_S)


def sample_pairs(spk2utts, n, rng, split, gender=None, hard_frac=0.0):
    """Balanced pairs. A fraction `hard_frac` of the negatives are gender-matched."""
    spks = sorted(spk2utts)
    by_g = {}
    for s in spks:
        by_g.setdefault(gender.get(s, "?") if gender else "?", []).append(s)
    out = []
    for i in range(n):
        if i % 2 == 0:  # same speaker, prefer different videos
            s = rng.choice(spks)
            u = spk2utts[s]
            a = rng.choice(u)
            other = [x for x in u if Path(x).parent != Path(a).parent] or [x for x in u if x != a]
            out.append(_vox_row(i, split, a, rng.choice(other), 1))
        elif gender and rng.random() < hard_frac:
            s1 = rng.choice(spks)
            s2 = rng.choice([x for x in by_g[gender[s1]] if x != s1])
            out.append(_vox_row(i, split, rng.choice(spk2utts[s1]), rng.choice(spk2utts[s2]), 0))
        else:
            s1, s2 = rng.sample(spks, 2)
            out.append(_vox_row(i, split, rng.choice(spk2utts[s1]), rng.choice(spk2utts[s2]), 0))
    return out


def voxceleb1(raw, out, workers=8, dev_wav=None, n_train=40000, n_val=2000, val_spk_frac=0.05, seed=0, hard_frac=0.8):
    """VoxCeleb1 same-speaker pairs (yes/no). raw: vox1_meta.csv, veri_test2.txt and test/wav/; dev_wav: the dev
    audio (<dev_wav>/id*/<video>/*.wav). Train/val pairs are sampled from dev speakers (val speakers disjoint);
    test = the VoxCeleb1-O cleaned trial list. Audio is used in place."""
    raw, out = Path(raw), Path(out)
    DEV = Path(dev_wav) if dev_wav else raw / "dev" / "wav"
    import csv
    gender = {r["VoxCeleb1 ID"]: r["Gender"] for r in csv.DictReader(open(raw / "vox1_meta.csv"), delimiter="\t")}
    spk2utts = defaultdict(list)
    for w in sorted(DEV.glob("id*/*/*.wav")):
        spk2utts[w.parts[-3]].append(str(w))
    rng = random.Random(seed)
    spks = sorted(spk2utts)
    val_spk = set(rng.sample(spks, int(len(spks) * val_spk_frac)))
    tr = {s: u for s, u in spk2utts.items() if s not in val_spk}
    va = {s: u for s, u in spk2utts.items() if s in val_spk}
    print(f"dev speakers {len(spks)} (train {len(tr)}, val {len(va)}), utterances {sum(map(len, spk2utts.values()))}")
    write_manifest(sample_pairs(tr, n_train, random.Random(seed + 1), "train"), out / "train.jsonl")
    # training pairs with 80 % of the negatives gender-matched (random negatives teach a gender shortcut)
    write_manifest(sample_pairs(tr, n_train, random.Random(seed + 1), "train", gender, hard_frac),
                   out / "train_hardneg.jsonl")
    write_manifest(sample_pairs(va, n_val, random.Random(seed + 2), "val"), out / "val.jsonl")
    test = []
    for i, line in enumerate(open(raw / "veri_test2.txt")):
        y, a, b = line.split()
        test.append(_vox_row(i, "test", str(raw / "test" / "wav" / a), str(raw / "test" / "wav" / b), int(y)))
    missing = [p for r in test for p in r["audio"] if not Path(p).exists()]
    assert not missing, f"{len(missing)} missing test files, e.g. {missing[:2]}"
    write_manifest(test, out / "test.jsonl")
    print(f"train {n_train}, val {n_val}, test {len(test)} (same {sum(r['target'] for r in test):.0f})")


# ------------------------------------------------------------------ ESC-50 (Choice, evaluation only)
ESC50_QUESTION = "Which sound is this?"
LABEL_POOL = Path(__file__).resolve().parents[2] / "data" / "choice_label_pool.txt"


def esc50(raw, out, workers=4, seed=0):
    """ESC-50 (evaluation only, CC BY-NC 3.0): all 2,000 clips in test.jsonl, the 50 category names as options.
    seen_label marks the 4 categories whose name is a label of the training mixture."""
    raw, out = Path(raw), Path(out)
    if (raw / "ESC-50-master").is_dir():  # the folder of the extracted archive
        raw = raw / "ESC-50-master"
    rows = list(csv.DictReader(open(raw / "meta" / "esc50.csv")))
    names = {int(r["target"]): r["category"].replace("_", " ") for r in rows}
    assert sorted(names) == list(range(50)), sorted(names)
    cands = [names[i] for i in range(50)]
    seen = {l.strip() for l in open(LABEL_POOL) if l.strip()}
    jobs = [(str(raw / "audio" / r["filename"]), str(out / "audio16k" / r["filename"]).replace(".wav", ".flac"))
            for r in rows]
    bad = _resample_jobs(jobs, workers)
    man = [dict(id=Path(r["filename"]).stem, dataset="esc50", split="test", subset=f"fold{r['fold']}",
                primitive="choice", audio=[dst], question=ESC50_QUESTION, candidates=cands, target=int(r["target"]),
                seen_label=names[int(r["target"])] in seen)
           for r, (src, dst) in zip(rows, jobs) if src not in bad]
    random.Random(seed + 1).shuffle(man)
    write_manifest(man, out / "test.jsonl")
    print("test", len(man), "seen-label categories:", sorted(c for c in cands if c in seen))


def _shuffled(rows, seed=1):
    random.Random(seed).shuffle(rows)
    return rows


def _resample_jobs(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        errs = [e for e in ex.map(_job, jobs, chunksize=32) if e]
    print(f"{len(errs)} resample errors", *errs[:5], sep="\n")
    return {e.split(":")[0] for e in errs}


def _job(a):
    try:
        resample_to_flac(*a)
        return None
    except Exception as e:
        return f"{a[0]}: {e}"


# ------------------------------------------------------------------ NSynth (Choice, 11 families)
NSYNTH_FAMILIES = ["bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed",
                   "string", "synth_lead", "vocal"]
NSYNTH_DESC = {"bass": "a bass", "brass": "a brass instrument", "flute": "a flute",
               "guitar": "a guitar", "keyboard": "a keyboard instrument",
               "mallet": "a mallet percussion instrument", "organ": "an organ",
               "reed": "a reed instrument", "string": "a bowed string instrument",
               "synth_lead": "a synthesizer lead", "vocal": "a human voice"}


def nsynth(raw, out, workers=8):
    """NSynth (CC BY 4.0): instrument family, 11 classes; official splits. raw holds nsynth-{train,valid,test}/."""
    cands = [NSYNTH_DESC[f] for f in NSYNTH_FAMILIES]
    for split, sub in [("train", "nsynth-train"), ("val", "nsynth-valid"), ("test", "nsynth-test")]:
        meta = json.load(open(raw / sub / "examples.json"))
        rows = []
        for k, m in meta.items():
            fam = m["instrument_family_str"]
            wav = raw / sub / "audio" / f"{k}.wav"
            if not wav.exists():  # sharded layout (to stay under a file-count quota): audio/<name prefix>/<name>.wav
                wav = raw / sub / "audio" / k.split("_")[0] / f"{k}.wav"
            rows.append(dict(id=k, dataset="nsynth", split=split, primitive="choice", audio=[str(wav)],
                             question="Which instrument family produced this musical note?",
                             candidates=cands, target=NSYNTH_FAMILIES.index(fam)))
        missing = [r for r in rows if not Path(r["audio"][0]).exists()]
        assert not missing, missing[:2]
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        print("nsynth", split, len(rows))


# ------------------------------------------------------------------ NonSpeech7k (Choice, 7 classes)
NS7K_DESC = {"breath": "breathing", "cough": "coughing", "crying": "crying", "laugh": "laughing",
             "screaming": "screaming", "sneeze": "sneezing", "yawn": "yawning"}


def nonspeech7k(raw, out, workers=8, seed=0):
    """Official train/test; val = 10% of train source recordings (File ID), so augmented copies
    of one recording never straddle train and val."""
    tr = list(csv.DictReader(open(raw / "train_meta.csv", encoding="utf-8", errors="replace")))
    te = list(csv.DictReader(open(raw / "test_meta.csv", encoding="utf-8", errors="replace")))
    fix = {"yawm": "yawn"}  # label typo in the official metadata
    for m in tr + te:
        c = m["Classname"].strip().lower()
        m["Classname"] = fix.get(c, c)
    names = sorted({m["Classname"] for m in tr + te})
    print("classes:", names)
    desc = [NS7K_DESC.get(n, n) for n in names]
    ids = sorted({m["File ID"] for m in tr})
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: len(ids) // 10])
    out_rows = defaultdict(list)
    jobs = []
    for split0, meta in [("train", tr), ("test", te)]:
        for m in meta:
            split = "val" if split0 == "train" and m["File ID"] in val_ids else split0
            src = raw / split0 / m["Filename"]
            dst = out / "audio16k" / split0 / (Path(m["Filename"]).stem + ".flac")
            jobs.append((str(src), str(dst)))
            out_rows[split].append((str(src), dict(
                id=f"{split0}_{Path(m['Filename']).stem}", dataset="nonspeech7k", split=split,
                primitive="choice", audio=[str(dst)], question="Which non-speech human sound is this?",
                candidates=desc, target=names.index(m["Classname"].strip().lower()))))
    bad = _resample_jobs(jobs, workers)
    for split, rs in out_rows.items():
        rows = [r for src, r in rs if src not in bad]
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        print("nonspeech7k", split, len(rows))


# ------------------------------------------------------------------ MMAU / MMSU (Choice, test only)
def _parquet_rows(files):
    import pyarrow.parquet as pq
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g).to_pylist()


def _bytes_to_flac(b, dst):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    dst = Path(dst)
    if dst.exists():
        return
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, np.clip(x, -1, 1), 16000, subtype="PCM_16")


def _strip_letter(c):
    c = c.strip()
    return c[4:].strip() if len(c) > 3 and c[0] == "(" and c[2] == ")" else c


def mmau(raw, out, workers=8):
    """MMAU test-mini (evaluation only): raw = the Hugging Face dataset gamma-lab-umd/MMAU-test-mini."""
    rows = []
    for i, r in enumerate(_parquet_rows([raw / "test_mini.parquet"])):
        meta = json.loads(r["other_attributes"])
        cands = [_strip_letter(c) for c in r["choices"]]
        ans = _strip_letter(r["answer"])
        if ans not in cands:
            print("skip (answer not in choices):", meta.get("id")); continue
        dst = out / "audio16k" / f"{meta['id']}.flac"
        _bytes_to_flac(r["context"]["bytes"], dst)
        rows.append(dict(id=meta["id"], dataset="mmau", split="test", primitive="choice", audio=[str(dst)],
                         question=r["instruction"], candidates=cands, target=cands.index(ans),
                         task=meta.get("task")))
    write_manifest(rows, out / "test.jsonl")
    print("mmau test-mini", len(rows))


def mmsu(raw, out, workers=8):
    """MMSU (evaluation only): raw = the Hugging Face dataset ddwang2000/MMSU."""
    rows = []
    for r in _parquet_rows(sorted((raw / "data").glob("*.parquet"))):
        cands = [r[f"choice_{x}"] for x in "abcd"]
        if r["answer_gt"] not in cands:
            print("skip (answer not in choices):", r["id"]); continue
        dst = out / "audio16k" / f"{r['id']}.flac"
        _bytes_to_flac(r["audio"]["bytes"], dst)
        rows.append(dict(id=r["id"], dataset="mmsu", split="test", primitive="choice", audio=[str(dst)],
                         question=r["question"], candidates=cands, target=cands.index(r["answer_gt"]),
                         task=r["task_name"]))
    write_manifest(rows, out / "test.jsonl")
    print("mmsu", len(rows))


def mmar(raw, out, workers=8):
    """MMAR (2025): 1,000 questions, 2-6 options, answers public (GitHub MMAR-meta.jsonl),
    audio from Hugging Face BoJack/MMAR."""
    import ast
    meta = [json.loads(l) for l in open(raw / "MMAR-meta.jsonl") if l.strip()]
    wavs = {p.name: p for p in raw.rglob("*.wav")}
    jobs, rows = [], []
    for m in meta:
        cands = m["choices"] if isinstance(m["choices"], list) else ast.literal_eval(m["choices"])
        if m["answer"] not in cands or Path(m["audio_path"]).name not in wavs:
            print("skip:", m["id"]); continue
        dst = out / "audio16k" / f"{m['id']}.flac"
        jobs.append((str(wavs[Path(m["audio_path"]).name]), str(dst)))
        rows.append(dict(id=m["id"], dataset="mmar", split="test", primitive="choice", audio=[str(dst)],
                         question=m["question"], candidates=cands, target=cands.index(m["answer"]),
                         modality=m.get("modality")))
    bad = _resample_jobs(jobs, workers)
    rows = [r for r, j in zip(rows, jobs) if j[0] not in bad]
    write_manifest(rows, out / "test.jsonl")
    print("mmar", len(rows))


# ------------------------------------------------------------------ In-the-Wild (Noul)
def inthewild(raw, out, workers=8, seed=0):
    """In-the-Wild deepfake detection (yes/no: genuine?); speaker-disjoint split."""
    if (raw / "release_in_the_wild").is_dir():
        raw = raw / "release_in_the_wild"
    meta = list(csv.DictReader(open(raw / "meta.csv")))
    spk = sorted({m["speaker"] for m in meta})
    rng = random.Random(seed)
    rng.shuffle(spk)
    n = len(spk)
    split_of = {s: ("test" if i < int(0.3 * n) else "val" if i < int(0.4 * n) else "train")
                for i, s in enumerate(spk)}
    jobs = [(str(raw / m["file"]), str(out / "audio16k" / (Path(m["file"]).stem + ".flac"))) for m in meta]
    bad = _resample_jobs(jobs, workers)
    by = defaultdict(list)
    for m, (src, dst) in zip(meta, jobs):
        if src in bad:
            continue
        by[split_of[m["speaker"]]].append(dict(
            id=Path(m["file"]).stem, dataset="inthewild", split=split_of[m["speaker"]], primitive="noul",
            audio=[dst], question="Is this a genuine recording of a real person speaking?",
            true_meaning="genuine human speech, not synthesized or deepfaked",
            target=1.0 if m["label"] == "bona-fide" else 0.0, speaker=m["speaker"]))
    for split, rows in by.items():
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        print("inthewild", split, len(rows), "bona-fide", int(sum(r["target"] for r in rows)))


# ------------------------------------------------------------------ PodSarc (Noul, sarcasm)
def podsarc(raw, out, workers=8, seed=0):
    """PodSarc (Interspeech 2025): final label = human_check where present (LLM disagreements),
    else the shared GPT-4o/LLaMA-3 label; reproduces 4,025 of the official 4,026 sarcastic
    utterances. No official split: episode-disjoint 80/10/10."""
    adir = raw / "audio"
    if not (adir / ".extracted").exists():
        with zipfile.ZipFile(raw / "audios.zip") as z:
            for n in z.namelist():
                if n.endswith(".mp3") and not n.startswith("__MACOSX"):
                    dst = adir / Path(n).name
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(z.read(n))
        (adir / ".extracted").touch()
    ann = json.load(open(raw / "llms_annotations_with_human_check.json"))
    eps = sorted({a["nid"].split("_")[0] for a in ann})
    random.Random(seed).shuffle(eps)
    n = len(eps)
    split_of = {e: ("test" if i < round(0.1 * n) else "val" if i < round(0.2 * n) else "train")
                for i, e in enumerate(eps)}
    jobs, rows = [], []
    for a in ann:
        hc = a.get("human_check")
        y = (hc == "sarcasm") if hc in ("sarcasm", "non-sarcasm") else bool(a["gpt4o_sarcasm"])
        src = adir / f"ospod-episode-{a['nid']}.mp3"
        if not src.exists():
            continue
        dst = out / "audio16k" / f"{a['nid']}.flac"
        jobs.append((str(src), str(dst)))
        rows.append(dict(id=a["nid"], dataset="podsarc", split=split_of[a["nid"].split("_")[0]],
                         primitive="noul", audio=[str(dst)], question="Is the speaker being sarcastic?",
                         true_meaning="the speaker is sarcastic", target=float(y)))
    bad = _resample_jobs(jobs, workers)
    rows = [r for r, j in zip(rows, jobs) if j[0] not in bad]
    for split in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == split]
        write_manifest(_shuffled(rs), out / f"{split}.jsonl")
        print("podsarc", split, len(rs), "sarcastic", int(sum(r["target"] for r in rs)))


# ------------------------------------------------------------------ MELD (Choice, 7 emotions)
MELD_EMO = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
MELD_DESC = {"neutral": "neutral", "joy": "joy", "surprise": "surprise", "anger": "anger",
             "sadness": "sadness", "disgust": "disgust", "fear": "fear"}


def _mp4_to_flac(a):
    src, dst, ffmpeg = a
    if Path(dst).exists():
        return None
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1",
                        "-ar", "16000", "-sample_fmt", "s16", dst], capture_output=True)
    return None if r.returncode == 0 and Path(dst).exists() else f"{src}: {r.stderr[-200:]!r}"


def meld(raw, out, workers=8, ffmpeg="ffmpeg"):
    """MELD emotion (7 classes); raw = MELD.Raw (the *_sent_emo.csv files and the extracted video folders).
    Audio is extracted from the videos with ffmpeg."""
    src_root = raw
    spec = [("train", "train_sent_emo.csv", "train_splits"), ("val", "dev_sent_emo.csv", "dev_splits_complete"),
            ("test", "test_sent_emo.csv", "output_repeated_splits_test")]
    cands = [MELD_DESC[e] for e in MELD_EMO]
    for split, csvf, vdir in spec:
        rows, jobs = [], []
        for m in csv.DictReader(open(src_root / csvf, encoding="utf-8", errors="replace")):
            name = f"dia{m['Dialogue_ID']}_utt{m['Utterance_ID']}"
            src = src_root / vdir / f"{name}.mp4"
            if not src.exists():
                continue
            dst = out / "audio16k" / split / f"{name}.flac"
            jobs.append((str(src), str(dst), ffmpeg))
            rows.append(dict(id=f"{split}_{name}", dataset="meld", split=split, primitive="choice",
                             audio=[str(dst)], question="Which emotion does the speaker express?",
                             candidates=cands, target=MELD_EMO.index(m["Emotion"].strip().lower())))
        with ProcessPoolExecutor(workers) as ex:
            errs = [e for e in ex.map(_mp4_to_flac, jobs, chunksize=16) if e]
        bad = {e.split(":")[0] for e in errs}
        print(f"meld {split}: {len(errs)} conversion errors", *errs[:3], sep="\n")
        rows = [r for r, j in zip(rows, jobs) if j[0] not in bad]
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        print("meld", split, len(rows))


# ------------------------------------------------------------------ BVCC (Score, MOS 1-5)
def bvcc(raw, out, workers=8):
    """BVCC / VoiceMOS 2022 main track (Score, MOS 1-5). raw = the main track folder after the official
    01_get.py / 02_gather.py / 03_preprocess.py scripts (scripts/download_data.sh bvcc)."""
    if (raw / "main" / "DATA").is_dir():
        raw = raw / "main" / "DATA"
    for split, f in [("train", "train_mos_list.txt"), ("val", "val_mos_list.txt"), ("test", "test_mos_list.txt")]:
        rows = []
        for line in open(raw / "sets" / f):
            name, mos = line.strip().split(",")
            wav = raw / "wav" / name
            if not wav.exists():
                continue
            rows.append(dict(id=Path(name).stem, dataset="bvcc", split=split, primitive="score", audio=[str(wav)],
                             question="How natural does this speech sound?",
                             criteria="0 = completely unnatural, 4 = completely natural",
                             levels=5, score_range=[1.0, 5.0], target=float(mos)))
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        print("bvcc", split, len(rows))


# ------------------------------------------------------------------ Common Voice zh-CN gender (Choice, 2)
# Substitute for DiDiSpeech (Qwen-Audio-Jev's Mandarin speaker-gender Choice set). Common Voice 11 zh-CN (CC0),
# converted to 16 kHz FLAC. Official splits are speaker-disjoint.
# Gender is self-reported; only male/female rows are kept. Per-speaker caps limit dominant speakers;
# val/test are additionally balanced 50/50 by subsampling the majority class.
CV_GENDER = ["male", "female"]
CV_DESC = {"male": "a male speaker", "female": "a female speaker"}


def _cv_rows(cv, cvs):
    by_spk = defaultdict(list)
    for m in csv.DictReader(open(cv / "transcript" / "zh-CN" / f"{cvs}.tsv", encoding="utf-8"),
                            delimiter="\t", quoting=csv.QUOTE_NONE):
        if m["gender"] in CV_GENDER:
            m["_src"] = cvs
            by_spk[m["client_id"]].append(m)
    return by_spk


def cvgender(raw, out, workers=8, ffmpeg="ffmpeg", seed=0, cap_train=60, cap_eval=10):
    """train = CV train + CV 'other' (not yet vote-validated) from speakers absent from dev/test,
    to get more speakers (train alone has 26 female speakers). raw = a copy of the Hugging Face dataset
    mozilla-foundation/common_voice_11_0 with transcript/zh-CN/*.tsv and the zh-CN audio archives extracted under
    audio/zh-CN/<split>/<shard>/."""
    cv = raw
    cands = [CV_DESC[g] for g in CV_GENDER]
    rng = random.Random(seed)
    dev, test = _cv_rows(cv, "dev"), _cv_rows(cv, "test")
    held = set(dev) | set(test)
    train = _cv_rows(cv, "train")
    assert not set(train) & held
    for spk, ms in _cv_rows(cv, "other").items():
        if spk not in held:
            train[spk].extend(ms)
    where = {}  # file name -> shard dir
    for cvs in ("train", "dev", "test", "other"):
        for shard in sorted((cv / "audio" / "zh-CN" / cvs).iterdir()):
            if shard.is_dir():
                for f in shard.iterdir():
                    where[f.name] = shard
    for split, by_spk, cap in [("train", train, cap_train), ("val", dev, cap_eval), ("test", test, cap_eval)]:
        sel = []
        for spk in sorted(by_spk):
            ms = sorted(by_spk[spk], key=lambda m: m["path"])
            rng.shuffle(ms)
            sel += [m for m in ms if m["path"] in where][:cap]
        if split != "train":  # balance classes
            per = {g: [m for m in sel if m["gender"] == g] for g in CV_GENDER}
            n = min(len(v) for v in per.values())
            sel = [m for g in CV_GENDER for m in rng.sample(per[g], n)]
        rows, jobs = [], []
        for m in sel:
            src = where[m["path"]] / m["path"]
            dst = out / "audio16k" / split / (Path(m["path"]).stem + ".flac")
            jobs.append((str(src), str(dst), ffmpeg))
            rows.append(dict(id=Path(m["path"]).stem, dataset="cvgender", split=split, primitive="choice",
                             audio=[str(dst)], speaker=m["client_id"][:16], cv_split=m["_src"],
                             question="What is the gender of the speaker?",
                             candidates=cands, target=CV_GENDER.index(m["gender"])))
        with ProcessPoolExecutor(workers) as ex:
            errs = [e for e in ex.map(_mp4_to_flac, jobs, chunksize=16) if e]
        bad = {e.split(":")[0] for e in errs}
        print(f"cvgender {split}: {len(errs)} conversion errors", *errs[:3], sep="\n")
        rows = [r for r, j in zip(rows, jobs) if j[0] not in bad]
        write_manifest(_shuffled(rows), out / f"{split}.jsonl")
        cnt = {g: sum(r["target"] == i for r in rows) for i, g in enumerate(CV_GENDER)}
        print("cvgender", split, len(rows), cnt, "speakers", len({r["speaker"] for r in rows}), flush=True)


TRAIN_SETS = {"cochlscene": cochlscene, "nsynth": nsynth, "nonspeech7k": nonspeech7k, "meld": meld,
              "cvgender": cvgender, "clothoaqa": clothoaqa, "voxceleb1": voxceleb1, "podsarc": podsarc,
              "inthewild": inthewild, "nisqa": nisqa, "bvcc": bvcc}
EVAL_SETS = {"esc50": esc50, "mmau": mmau, "mmsu": mmsu, "mmar": mmar}


def main(argv=None):
    sets = {**TRAIN_SETS, **EVAL_SETS}
    ap = argparse.ArgumentParser(description="Prepare a dataset: 16 kHz mono audio + manifests.")
    ap.add_argument("dataset", choices=sorted(sets))
    ap.add_argument("--root", default=os.environ.get("OPTIO_DATA"), help="data root (default: $OPTIO_DATA)")
    ap.add_argument("--raw", help="the raw download / your copy (default: <root>/<dataset>/raw)")
    ap.add_argument("--dev-wav", help="voxceleb1: folder of the dev audio (<dev-wav>/id*/<video>/*.wav)")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="meld, cvgender: ffmpeg executable")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("--root or OPTIO_DATA is required")
    out = Path(a.root) / a.dataset
    raw = Path(a.raw) if a.raw else out / "raw"
    kw = {}
    if a.dataset == "voxceleb1":
        kw["dev_wav"] = a.dev_wav
    if a.dataset in ("meld", "cvgender"):
        kw["ffmpeg"] = a.ffmpeg
    sets[a.dataset](raw, out, a.workers, **kw)


if __name__ == "__main__":
    main()
