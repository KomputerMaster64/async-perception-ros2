#!/usr/bin/env bash
set -euo pipefail

# Downloads a BOP Benchmark YCB-Video (ycbv) sample sequence for local rosbag2
# conversion, verifies scene_gt.json presence, and automatically falls back to
# standalone GT annotations or a single ycbv_train_real sequence if needed.

BOP_YCBV_BASE_URL="${BOP_YCBV_BASE_URL:-https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main}"
SCENE_ID="000048"
FALLBACK_TRAIN_SCENE="000000"
OUT_DIR="datasets/raw/ycbv"
FORCE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --scene <id>                 6-digit BOP ycbv test scene ID (default: 000048)
  --fallback-train-scene <id>  6-digit ycbv_train_real fallback scene (default: 000000)
  --out <dir>                  Output directory (default: datasets/raw/ycbv)
  --force                      Re-extract scene even if already present
  -h, --help                   Show this help message

Environment:
  BOP_YCBV_BASE_URL            Override HuggingFace BOP ycbv mirror base URL
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene)
      SCENE_ID="$2"
      shift 2
      ;;
    --fallback-train-scene)
      FALLBACK_TRAIN_SCENE="$2"
      shift 2
      ;;
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

for cmd in curl unzip python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required command '$cmd' not found on PATH." >&2
    exit 1
  fi
done

ARCHIVE_DIR="${OUT_DIR}/archives"
mkdir -p "${ARCHIVE_DIR}" "${OUT_DIR}/models"

download_file() {
  local url="$1"
  local dest="$2"
  echo "==> Downloading ${url}"
  echo "    -> ${dest}"
  curl -fL -C - --retry 3 --retry-delay 2 --progress-bar -o "${dest}" "${url}"
}

remote_zip_extract() {
  # Selectively extracts matching entries from a remote ZIP archive using HTTP
  # Range requests so multi-GB archives (e.g. ycbv_train_real.zip) do not need
  # to be downloaded in full.
  local url="$1"
  local prefix="$2"
  local dest_dir="$3"
  local max_files="${4:-0}"

  python3 - "$url" "$prefix" "$dest_dir" "$max_files" <<'PY'
import io
import os
import sys
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.final_url = resp.geturl()
            length = resp.headers.get("Content-Length")
            if length is None:
                raise RuntimeError(f"Server did not return Content-Length for {url}")
            self.size = int(length)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + size - 1)
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status not in (200, 206):
                raise RuntimeError(f"Unexpected HTTP status {resp.status}")
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


url, prefix, dest_dir, max_files_str = sys.argv[1:5]
max_files = int(max_files_str)

raw = HTTPRangeFile(url)
buf = io.BufferedReader(raw, buffer_size=1024 * 1024)
extracted = 0
with zipfile.ZipFile(buf) as zf:
    members = [m for m in zf.namelist() if m.startswith(prefix) and not m.endswith("/")]
    if not members:
        # Also tolerate archives without a top-level folder prefix
        alt_prefix = prefix.split("/", 1)[-1] if "/" in prefix else prefix
        members = [m for m in zf.namelist() if m.startswith(alt_prefix) and not m.endswith("/")]
    if not members:
        raise RuntimeError(f"No entries matching '{prefix}' found in {url}")
    if max_files > 0:
        members = members[:max_files]
    for member in members:
        out_path = os.path.join(dest_dir, member)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with zf.open(member) as src, open(out_path, "wb") as dst:
            dst.write(src.read())
        extracted += 1

print(f"Extracted {extracted} file(s) matching '{prefix}' into '{dest_dir}'.")
PY
}

validate_scene_gt() {
  local gt_path="$1"
  python3 - "$gt_path" <<'PY'
import json
import sys

gt_path = sys.argv[1]
try:
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as exc:
    print(f"scene_gt validation failed ({gt_path}): {exc}", file=sys.stderr)
    sys.exit(1)

if not isinstance(data, dict) or len(data) == 0:
    print(f"scene_gt validation failed ({gt_path}): empty or non-dict JSON", file=sys.stderr)
    sys.exit(1)

valid_entries = 0
for frame_id, objs in data.items():
    if not isinstance(objs, list):
        continue
    for obj in objs:
        if (
            isinstance(obj, dict)
            and "obj_id" in obj
            and isinstance(obj.get("cam_R_m2c"), list)
            and len(obj["cam_R_m2c"]) == 9
            and isinstance(obj.get("cam_t_m2c"), list)
            and len(obj["cam_t_m2c"]) == 3
        ):
            valid_entries += 1

if valid_entries == 0:
    print(f"scene_gt validation failed ({gt_path}): no valid cam_R_m2c/cam_t_m2c poses found", file=sys.stderr)
    sys.exit(1)

print(f"Validated {gt_path}: {len(data)} frames, {valid_entries} object pose annotations.")
PY
}

# 1. Fetch models_info.json (tiny metadata file inside ycbv_models.zip)
MODELS_INFO_PATH="${OUT_DIR}/models/models_info.json"
if [[ ! -f "${MODELS_INFO_PATH}" || "${FORCE}" -eq 1 ]]; then
  echo "==> Fetching models_info.json via HTTP range from ycbv_models.zip"
  if ! remote_zip_extract "${BOP_YCBV_BASE_URL}/ycbv_models.zip" "models/models_info.json" "${OUT_DIR}" 1; then
    echo "WARN: Range extraction failed; downloading full ycbv_models.zip instead."
    MODELS_ZIP="${ARCHIVE_DIR}/ycbv_models.zip"
    download_file "${BOP_YCBV_BASE_URL}/ycbv_models.zip" "${MODELS_ZIP}"
    unzip -q -o "${MODELS_ZIP}" "models/models_info.json" -d "${OUT_DIR}" || \
      unzip -q -o "${MODELS_ZIP}" "models_info.json" -d "${OUT_DIR}/models"
  fi
fi

# 2. Download ycbv_test_bop19.zip and extract the target test sequence
TEST_ZIP="${ARCHIVE_DIR}/ycbv_test_bop19.zip"
SCENE_DIR="${OUT_DIR}/test/${SCENE_ID}"

if [[ ! -f "${TEST_ZIP}" ]]; then
  download_file "${BOP_YCBV_BASE_URL}/ycbv_test_bop19.zip" "${TEST_ZIP}"
else
  echo "==> Reusing cached archive: ${TEST_ZIP}"
fi

if [[ ! -d "${SCENE_DIR}/rgb" || "${FORCE}" -eq 1 ]]; then
  echo "==> Inspecting and extracting scene ${SCENE_ID} from ${TEST_ZIP}"
  mkdir -p "${OUT_DIR}/test"
  ZIP_LIST="$(unzip -Z1 "${TEST_ZIP}")"
  if grep -q "^test/${SCENE_ID}/" <<< "${ZIP_LIST}"; then
    unzip -q -o "${TEST_ZIP}" "test/${SCENE_ID}/*" -d "${OUT_DIR}"
  elif grep -q "^${SCENE_ID}/" <<< "${ZIP_LIST}"; then
    unzip -q -o "${TEST_ZIP}" "${SCENE_ID}/*" -d "${OUT_DIR}/test"
  else
    echo "ERROR: Scene '${SCENE_ID}' not found inside ${TEST_ZIP}." >&2
    echo "Available scenes:" >&2
    awk -F/ '{print ($1=="test" ? $2 : $1)}' <<< "${ZIP_LIST}" | sort -u >&2
    exit 1
  fi
fi

# 3. Verify scene_gt.json in extracted test scene; run fallback chain if absent
RESOLVED_SCENE_DIR="${SCENE_DIR}"
GT_FILE="${SCENE_DIR}/scene_gt.json"

echo "==> Checking for scene_gt.json in ${SCENE_DIR}"
if [[ -f "${GT_FILE}" ]] && validate_scene_gt "${GT_FILE}"; then
  echo "==> Found valid scene_gt.json inside ycbv_test_bop19.zip."
else
  echo "WARN: scene_gt.json missing or invalid in ycbv_test_bop19.zip for scene ${SCENE_ID}."
  echo "==> Fallback 1: Trying standalone test GT archive (ycbv_test_gt.zip)..."

  GT_OK=0
  if remote_zip_extract "${BOP_YCBV_BASE_URL}/ycbv_test_gt.zip" "test/${SCENE_ID}/scene_gt.json" "${OUT_DIR}" 1 2>/dev/null; then
    if [[ -f "${GT_FILE}" ]] && validate_scene_gt "${GT_FILE}"; then
      GT_OK=1
      echo "==> Fallback 1 succeeded: extracted ${GT_FILE} from ycbv_test_gt.zip."
    fi
  elif curl -fsI "${BOP_YCBV_BASE_URL}/ycbv_test_gt.zip" >/dev/null 2>&1; then
    GT_ZIP="${ARCHIVE_DIR}/ycbv_test_gt.zip"
    download_file "${BOP_YCBV_BASE_URL}/ycbv_test_gt.zip" "${GT_ZIP}"
    unzip -q -o "${GT_ZIP}" "test/${SCENE_ID}/scene_gt.json" -d "${OUT_DIR}" || \
      unzip -q -o "${GT_ZIP}" "${SCENE_ID}/scene_gt.json" -d "${OUT_DIR}/test"
    if [[ -f "${GT_FILE}" ]] && validate_scene_gt "${GT_FILE}"; then
      GT_OK=1
      echo "==> Fallback 1 succeeded via downloaded ycbv_test_gt.zip."
    fi
  fi

  if [[ "${GT_OK}" -ne 1 ]]; then
    echo "WARN: Standalone test GT archive unavailable."
    echo "==> Fallback 2: Selectively extracting train_real/${FALLBACK_TRAIN_SCENE} from ycbv_train_real.zip via HTTP range..."
    mkdir -p "${OUT_DIR}/train_real"
    remote_zip_extract \
      "${BOP_YCBV_BASE_URL}/ycbv_train_real.zip" \
      "train_real/${FALLBACK_TRAIN_SCENE}/" \
      "${OUT_DIR}" \
      0

    if [[ -d "${OUT_DIR}/train_real/${FALLBACK_TRAIN_SCENE}" ]]; then
      RESOLVED_SCENE_DIR="${OUT_DIR}/train_real/${FALLBACK_TRAIN_SCENE}"
    elif [[ -d "${OUT_DIR}/${FALLBACK_TRAIN_SCENE}" ]]; then
      mv "${OUT_DIR}/${FALLBACK_TRAIN_SCENE}" "${OUT_DIR}/train_real/${FALLBACK_TRAIN_SCENE}"
      RESOLVED_SCENE_DIR="${OUT_DIR}/train_real/${FALLBACK_TRAIN_SCENE}"
    fi
    validate_scene_gt "${RESOLVED_SCENE_DIR}/scene_gt.json"
    echo "==> Fallback 2 succeeded: using ${RESOLVED_SCENE_DIR}."
  fi
fi

# 4. Final integrity check & summary
python3 - "${RESOLVED_SCENE_DIR}" "${MODELS_INFO_PATH}" <<'PY'
import glob
import json
import os
import sys

scene_dir, models_info = sys.argv[1:3]
cam_path = os.path.join(scene_dir, "scene_camera.json")
gt_path = os.path.join(scene_dir, "scene_gt.json")

for req in (cam_path, gt_path):
    if not os.path.isfile(req):
        raise SystemExit(f"ERROR: Missing required file: {req}")

with open(cam_path, "r", encoding="utf-8") as f:
    cam_data = json.load(f)
with open(gt_path, "r", encoding="utf-8") as f:
    gt_data = json.load(f)

rgb_files = sorted(glob.glob(os.path.join(scene_dir, "rgb", "*")))
depth_files = sorted(glob.glob(os.path.join(scene_dir, "depth", "*")))
if not rgb_files or not depth_files:
    raise SystemExit(f"ERROR: Missing rgb or depth frames under {scene_dir}")

first_cam = next(iter(cam_data.values()))
depth_scale = first_cam.get("depth_scale", 1.0)
obj_ids = sorted({entry["obj_id"] for entries in gt_data.values() for entry in entries})

print("\n=== BOP YCB-V Sample Ready ===")
print(f"Scene directory : {scene_dir}")
print(f"RGB frames      : {len(rgb_files)}")
print(f"Depth frames    : {len(depth_files)}")
print(f"Camera entries  : {len(cam_data)} (depth_scale={depth_scale})")
print(f"GT entries      : {len(gt_data)} frames, object IDs={obj_ids}")
print(f"Models info     : {models_info if os.path.isfile(models_info) else 'not present'}")
PY
