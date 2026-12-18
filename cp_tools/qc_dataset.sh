#!/usr/bin/env bash
# Build one training dataset from one or more raw recordings, then audit and verify it.
#
#   cp_tools/qc_dataset.sh <out_name> <raw_name> [<raw_name> ...]
#
# Steps (all in the general environment, from the repository root):
#   1. merge the raw recordings (datasets/$HF_USER/<raw_name>) into datasets/$HF_USER/<out_name>_raw
#      (a single raw recording is copied instead of merged);
#   2. audit every episode's final frame against the graded success term
#      (cp_tools/audit_cup_stacking.py) and write the result to outputs/qc/<out_name>; with MAX_STOP=<frames>
#      in the environment, also reject episodes in which the lifted cup stands still for longer;
#   3. delete the failing episodes into datasets/$HF_USER/<out_name> (or copy if none fail); the videos of the other
#      episodes are copied, not encoded again (cp_tools/drop_episodes.py);
#   4. ingest the result into stores/<out_name> and verify it against all four specs.
#
# Uses `uv run`, so any shell with uv works. If .venv carries the CUDA 12.8 build of torch
# (cp_tools/README.md), export UV_NO_SYNC=1 first.
set -euo pipefail

HF_USER="${HF_USER:-vincenttseng26}"
SPECS_DIR="${SPECS_DIR:-my_specs/cup_stacking}"
OUT="$1"; shift
[ "$#" -ge 1 ] || { echo "usage: $0 <out_name> <raw_name> [<raw_name> ...]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# lerobot-edit-dataset resolves datasets as $HF_LEROBOT_HOME/<repo_id> when --root is not given
# (with --root, merge reads each dataset AT root but writes to root/<repo_id>, which is inconsistent).
export HF_LEROBOT_HOME="${ROOT}/datasets"
DS="${HF_LEROBOT_HOME}/${HF_USER}"
LOGDIR="${ROOT}/outputs/qc/${OUT}"
AUDIT=(uv run python cp_tools/audit_cup_stacking.py ${MAX_STOP:+--max-stop "${MAX_STOP}"})

for name in "$@"; do
    [ -f "${DS}/${name}/meta/info.json" ] || { echo "missing dataset ${DS}/${name}" >&2; exit 1; }
done
for d in "${DS}/${OUT}_raw" "${DS}/${OUT}" "stores/${OUT}" "${LOGDIR}"; do
    [ ! -e "$d" ] || { echo "refusing to overwrite existing $d" >&2; exit 1; }
done
mkdir -p "${LOGDIR}"

echo "== 1. merge $* -> ${OUT}_raw"
if [ "$#" -eq 1 ]; then
    cp -a "${DS}/$1" "${DS}/${OUT}_raw"
else
    ids=""
    for name in "$@"; do ids="${ids:+${ids}, }'${HF_USER}/${name}'"; done
    uv run lerobot-edit-dataset --repo_id "${HF_USER}/${OUT}_raw" \
        --operation.type merge --operation.repo_ids "[${ids}]" 2>&1 | tee "${LOGDIR}/merge.log"
fi

echo "== 2. audit against the graded success term${MAX_STOP:+, stops of more than ${MAX_STOP} frames}"
"${AUDIT[@]}" "${DS}/${OUT}_raw" --json "${LOGDIR}/audit.json" \
    | tee "${LOGDIR}/audit.txt"
failing="$(uv run python -c "import json,sys; print(json.load(open(sys.argv[1]))['failing'])" "${LOGDIR}/audit.json")"

echo "== 3. drop failing episodes: ${failing}"
if [ "${failing}" = "[]" ]; then
    cp -a "${DS}/${OUT}_raw" "${DS}/${OUT}"
    # keep the repo_id inside the copy consistent with its folder name is not needed by LeRobot
    # (repo_id comes from the caller), so a plain copy is enough.
else
    # not `lerobot-edit-dataset --operation.type delete_episodes`, which encodes the videos of the other episodes again
    uv run python cp_tools/drop_episodes.py "${HF_USER}/${OUT}_raw" "${HF_USER}/${OUT}" "${failing}" 2>&1 \
        | tee "${LOGDIR}/delete.log"
fi
"${AUDIT[@]}" "${DS}/${OUT}" --json "${LOGDIR}/audit_final.json" \
    | tee "${LOGDIR}/audit_final.txt"

echo "== 4. ingest + verify (${SPECS_DIR})"
uv run python scripts/store.py ingest --dataset "${DS}/${OUT}" 2>&1 | tee "${LOGDIR}/ingest.log"
# No --json: upstream scripts/store.py:75 json.dumps() crashes on xsd:decimal spec values (Decimal),
# e.g. "cp:areaXMin 8.80". The text report, findings/*.ttl and figures/ are complete without it.
set +e
uv run python scripts/store.py verify --store "stores/${OUT}" \
    --spec "${SPECS_DIR}/object_pose.ttl" "${SPECS_DIR}/image_augmentation.ttl" "${SPECS_DIR}/object_property.ttl" \
           "${SPECS_DIR}/relative_position.ttl" \
    --format text 2>&1 | tee "${LOGDIR}/verify.txt"
rc="${PIPESTATUS[0]}"
set -e
echo "verify exit code: ${rc} (0 = every spec met, 1 = some spec not met)"
echo "QC done: dataset ${DS}/${OUT}, store stores/${OUT}, logs ${LOGDIR}"
