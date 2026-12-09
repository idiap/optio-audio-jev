#!/bin/bash
# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0
#
# Download the public datasets of the paper into $OPTIO_DATA/<dataset>/raw (checksums verified where the host
# publishes them), then run `optio-prepare <dataset>`. Each step is skipped when already done, so the script can
# simply be rerun after a failure. Read each dataset's licence before use (README, "Datasets").
#
#   export OPTIO_DATA=/path/to/data
#   bash scripts/download_data.sh cochlscene nsynth ...      # or: all
#
# Not downloadable by script (see the README): VoxCeleb1 dev audio, MELD, Common Voice 11 zh-CN.
# voxceleb1 here fetches the VoxCeleb1 test audio and needs the key you receive by email after requesting access
# (https://mm.kaist.ac.kr/datasets/voxceleb/): VOX_KEY=... bash scripts/download_data.sh voxceleb1
# bvcc runs the official VoiceMOS scripts, which ask you to accept the Blizzard Challenge terms of use.
set -euo pipefail
: "${OPTIO_DATA:?set OPTIO_DATA to the data root}"

fetch() {  # file md5|- url : download into the current folder, verify, mark done
  local f=$1 md5=$2 url=$3
  [ -f "$f.ok" ] && return 0
  wget -q --show-progress -c -O "$f" "$url"
  [ "$md5" = - ] || echo "$md5  $f" | md5sum -c --quiet
  touch "$f.ok"
}
hf_dataset() {  # repo folder
  python - "$1" "$2" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2]))
PY
}
raw() { mkdir -p "$OPTIO_DATA/$1/raw" && cd "$OPTIO_DATA/$1/raw"; }

cochlscene() {  # Zenodo 7080122, CC BY-SA 3.0; split zip, extracted with 7z
  raw cochlscene
  declare -A M=([CochlScene.z01]=9ee5c5329f068bc1745d4497da74716b [CochlScene.z02]=c72d0c9c31d8e615b3da8489557fe41d
                [CochlScene.z03]=30038e305952803465c8f9f62e317a8d [CochlScene.z04]=e7f7cbcda3f411f3a9c3f4ccd4adf7bc
                [CochlScene.z05]=9550f2b73894c83742cde422d0b2cac4 [CochlScene.zip]=492b955f93aa74287caec1c86a83235f)
  [ -f .extracted ] && return 0
  for f in "${!M[@]}"; do fetch "$f" "${M[$f]}" "https://zenodo.org/records/7080122/files/$f?download=1"; done
  7z x -y -bd CochlScene.zip > 7z.log && touch .extracted && rm -f CochlScene.z0? CochlScene.zip
}
nsynth() {  # Magenta, CC BY 4.0
  raw nsynth
  for s in train valid test; do
    f=nsynth-$s.jsonwav.tar.gz
    [ -f "$f.done" ] && continue
    fetch "$f" - "http://download.magenta.tensorflow.org/datasets/nsynth/$f" && tar -xzf "$f" && rm -f "$f" && touch "$f.done"
  done
}
nonspeech7k() {  # Zenodo 6967442
  raw nonspeech7k
  fetch train.zip 6841287789e0cddb60174eb7bbde8d64 "https://zenodo.org/api/records/6967442/files/train.zip/content"
  fetch test.zip 791585589019d07e01ef427675f75eca "https://zenodo.org/api/records/6967442/files/test.zip/content"
  fetch train_meta.csv cf8f7a57d49c43dd4e5c05c3707291d3 "https://zenodo.org/api/records/6967442/files/metadata%20of%20train%20set%20.csv/content"
  fetch test_meta.csv 872465ca83b24dc80f1483ff50dbeef3 "https://zenodo.org/api/records/6967442/files/metadata%20of%20test%20set.csv/content"
  for z in train.zip test.zip; do [ -f "$z.extracted" ] || { unzip -q -o "$z" && touch "$z.extracted" && rm -f "$z"; }; done
}
clothoaqa() {  # Zenodo 6473207
  raw clothoaqa
  declare -A M=([audio_files.zip]=48c2c46ccd71dc06121228e2ed68d6b9 [clotho_aqa_train.csv]=508513b91001ab17e641eaaa162ca045
                [clotho_aqa_val.csv]=41b8f6d906a57d7a5a4ee02bbcdefcc9 [clotho_aqa_test.csv]=6fd0e75dffba561805fa37c668ce99a4
                [clotho_aqa_metadata.csv]=e555d8a5a4b275ca7c437a33c0739d65)
  for f in "${!M[@]}"; do fetch "$f" "${M[$f]}" "https://zenodo.org/records/6473207/files/$f?download=1"; done
  [ -f .extracted ] || { unzip -q -o audio_files.zip -d audio && touch .extracted && rm -f audio_files.zip; }
}
voxceleb1() {  # test audio (key from the VoxCeleb organisers), metadata and the cleaned VoxCeleb1-O trial list
  : "${VOX_KEY:?set VOX_KEY (the access key sent by the VoxCeleb organisers)}"
  raw voxceleb1
  fetch vox1_test_wav.zip 185fdc63c3c739954633d50379a3d102 "https://cn01.mmai.io/download/voxceleb?key=${VOX_KEY}&file=vox1_test_wav.zip"
  [ -f .extracted ] || { unzip -q -o vox1_test_wav.zip -d test && touch .extracted && rm -f vox1_test_wav.zip; }
  fetch veri_test2.txt - "https://mm.kaist.ac.kr/datasets/voxceleb/meta/veri_test2.txt"
  fetch vox1_meta.csv - "https://mm.kaist.ac.kr/datasets/voxceleb/meta/vox1_meta.csv"
  echo "VoxCeleb1 dev audio: pass your copy with optio-prepare voxceleb1 --dev-wav DIR (DIR/id*/<video>/*.wav)"
}
podsarc() {  # Google Drive folder of the PodSarc authors (needs gdown)
  raw podsarc
  [ -f .done ] || { gdown --folder "https://drive.google.com/drive/folders/1VZbhgonsEImFPeZBPPl336nXJAD9Xb3M" -O . && touch .done; }
}
inthewild() {
  raw inthewild
  hf_dataset mueller91/In-The-Wild .
  [ -f .extracted ] || { [ ! -f release_in_the_wild.zip ] || unzip -q -o release_in_the_wild.zip; touch .extracted; rm -f release_in_the_wild.zip; }
}
nisqa() {  # Zenodo 4728081
  raw nisqa
  [ -f .extracted ] || { fetch NISQA_Corpus.zip - "https://zenodo.org/record/4728081/files/NISQA_Corpus.zip?download=1" \
                         && unzip -q -o NISQA_Corpus.zip && touch .extracted && rm -f NISQA_Corpus.zip; }
}
bvcc() {  # VoiceMOS 2022 main track (Zenodo 6572573) + the Blizzard audio fetched by the official scripts (needs sox)
  raw bvcc
  [ -f main.done ] || { fetch main.tar.gz - "https://zenodo.org/records/6572573/files/main.tar.gz?download=1" \
                        && tar -xzf main.tar.gz && rm -f main.tar.gz && touch main.done; }
  cd main
  [ -f .prepared ] && return 0
  bash install_sv56.sh
  export PATH="$PWD/STL-2009/src/sv56:$PATH"
  python3 -I 01_get.py      # asks you to accept the Blizzard Challenge terms of use (research only)
  python3 -I 02_gather.py
  python3 -I 03_preprocess.py
  touch .prepared
}
esc50() {  # evaluation only, CC BY-NC 3.0
  raw esc50
  [ -f .extracted ] || { fetch ESC-50-master.zip - "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip" \
                         && unzip -q -o ESC-50-master.zip && touch .extracted && rm -f ESC-50-master.zip; }
}
mmau() { raw mmau; hf_dataset gamma-lab-umd/MMAU-test-mini .; }
mmsu() { raw mmsu; hf_dataset ddwang2000/MMSU .; }
mmar() {
  raw mmar
  fetch MMAR-meta.jsonl - https://raw.githubusercontent.com/ddlBoJack/MMAR/main/MMAR-meta.jsonl
  hf_dataset BoJack/MMAR .
  for z in *.zip *.tar.gz; do [ -f "$z" ] || continue; case $z in *.zip) unzip -q -o "$z";; *) tar -xzf "$z";; esac; done
}

ALL="cochlscene nsynth nonspeech7k clothoaqa voxceleb1 podsarc inthewild nisqa bvcc esc50 mmau mmsu mmar"
[ $# -gt 0 ] || { echo "usage: $0 dataset ... | all   ($ALL)"; exit 1; }
[ "$1" = all ] && set -- $ALL
for d in "$@"; do
  case " $ALL " in *" $d "*) ;; *) echo "unknown dataset $d"; exit 1;; esac
  echo "== $d"; ( "$d" ); echo "== $d downloaded; next: optio-prepare $d"
done
