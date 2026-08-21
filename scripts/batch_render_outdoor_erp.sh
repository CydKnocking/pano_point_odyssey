#!/usr/bin/env bash
# Batch-generate outdoor + ERP Point Odyssey sequences.
#
# Layout:
#   /media/knocking/Expansion/datasets/pano_point_odyssey/seq_XXXXX/
# Parallelism:
#   10 concurrent export_annotation_human.py jobs × 10 rounds = 100 sequences
#
# Usage (from repo root or any cwd):
#   bash scripts/batch_render_outdoor_erp.sh
#   bash scripts/batch_render_outdoor_erp.sh --start 0 --count 100 --parallel 10
#   bash scripts/batch_render_outdoor_erp.sh --no_front_room
#   bash scripts/batch_render_outdoor_erp.sh --dry_run
#
# --no_front_room: skip 3D-FRONT room shell (open outdoor Plane + HDRI only).
#
# Ctrl+C / SIGTERM kills this script and the full worker process trees
# (python → blender children), not only the parent shell.

set -u
# Enable job control so each background worker gets its own process group
# (PGID == worker PID). Then we can kill -TERM -$pgid to reap descendants.
set -m

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

export PATH="/home/knocking/caoyingdian/blender_3.3.0/blender-3.3.0-linux-x64:${PATH}"

DATASET_ROOT="/media/knocking/Expansion/datasets/pano_point_odyssey"
START_IDX=0
COUNT=100
PARALLEL=10
DRY_RUN=0
SKIP_EXISTING=1
NO_FRONT_ROOM=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset_root) DATASET_ROOT="$2"; shift 2 ;;
    --start)        START_IDX="$2"; shift 2 ;;
    --count)        COUNT="$2"; shift 2 ;;
    --parallel)     PARALLEL="$2"; shift 2 ;;
    --no_skip)      SKIP_EXISTING=0; shift ;;
    --no_front_room) NO_FRONT_ROOM=1; shift ;;
    --dry_run)      DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

END_IDX=$((START_IDX + COUNT - 1))
LOG_DIR="${DATASET_ROOT}/_logs"
mkdir -p "$DATASET_ROOT" "$LOG_DIR"

if [[ "$NO_FRONT_ROOM" -eq 1 ]]; then
  FRONT_ROOM_STATUS="off (--no_front_room)"
else
  FRONT_ROOM_STATUS="on (3D-FRONT shell)"
fi

echo "============================================================"
echo "Repo:          $REPO_ROOT"
echo "Dataset root:  $DATASET_ROOT"
echo "Sequences:     seq_$(printf '%05d' "$START_IDX") .. seq_$(printf '%05d' "$END_IDX")  ($COUNT total)"
echo "Parallelism:   $PARALLEL jobs / round"
echo "Rounds:        $(( (COUNT + PARALLEL - 1) / PARALLEL ))"
echo "Skip existing: $SKIP_EXISTING"
echo "Front room:    $FRONT_ROOM_STATUS"
echo "Dry run:       $DRY_RUN"
echo "============================================================"

fail_count=0
done_count=0
pending=()          # worker PIDs (== PGIDs under set -m)
INTERRUPTED=0

# Recursively signal a PID and all of its descendants.
signal_tree() {
  local sig="$1"
  local pid="$2"
  local child
  # Depth-first: children first, then parent.
  while IFS= read -r child; do
    [[ -n "$child" ]] || continue
    signal_tree "$sig" "$child"
  done < <(pgrep -P "$pid" 2>/dev/null || true)
  kill "-$sig" "$pid" 2>/dev/null || true
}

kill_all_workers() {
  local pid
  echo "[INTERRUPT] Sending SIGTERM to worker process groups..."

  for pid in "${pending[@]+"${pending[@]}"}"; do
    # Process-group kill (covers sleep/python/sh/blender in the group).
    kill -TERM -"$pid" 2>/dev/null || true
    signal_tree TERM "$pid"
  done

  # Sweep by command line in case anything left the process group.
  # Match only jobs writing into this dataset root (avoid killing unrelated Blender).
  pkill -TERM -f "export_annotation_human.py --output_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -TERM -f "render_human.py.*--output_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -TERM -f "export_obj.py.*--output_dir ${DATASET_ROOT}" 2>/dev/null || true
  pkill -TERM -f "openexr_utils --data_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -TERM -f "convert_erp_depth --data_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -TERM -f "gen_tracking --data_root ${DATASET_ROOT}/" 2>/dev/null || true

  sleep 2

  echo "[INTERRUPT] Sending SIGKILL to remaining workers..."
  for pid in "${pending[@]+"${pending[@]}"}"; do
    kill -KILL -"$pid" 2>/dev/null || true
    signal_tree KILL "$pid"
  done
  pkill -KILL -f "export_annotation_human.py --output_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -KILL -f "render_human.py.*--output_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -KILL -f "export_obj.py.*--output_dir ${DATASET_ROOT}" 2>/dev/null || true
  pkill -KILL -f "openexr_utils --data_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -KILL -f "convert_erp_depth --data_dir ${DATASET_ROOT}/" 2>/dev/null || true
  pkill -KILL -f "gen_tracking --data_root ${DATASET_ROOT}/" 2>/dev/null || true

  # Reap so we don't leave zombies.
  for pid in "${pending[@]+"${pending[@]}"}"; do
    wait "$pid" 2>/dev/null || true
  done
  pending=()
}

on_interrupt() {
  if [[ "$INTERRUPTED" -eq 1 ]]; then
    return
  fi
  INTERRUPTED=1
  # Ignore further Ctrl+C while cleaning up.
  trap '' INT TERM
  echo ""
  echo "[INTERRUPT] Caught signal — stopping all parallel jobs..."
  kill_all_workers
  echo "[INTERRUPT] Done. Exiting."
  exit 130
}

trap on_interrupt INT TERM

# Same flags as scripts/render_outdoor.sh
run_one_seq() {
  local idx="$1"
  local name
  name="$(printf 'seq_%05d' "$idx")"
  local out_dir="${DATASET_ROOT}/${name}"
  local log_file="${LOG_DIR}/${name}.log"

  if [[ "$SKIP_EXISTING" -eq 1 ]]; then
    # Treat as done if perspective RGB for last requested frame exists (num_frames=300 → frame_0300).
    if [[ -f "${out_dir}/images/frame_0300.png" ]]; then
      echo "[SKIP] ${name} (already has images/frame_0300.png)"
      return 0
    fi
  fi

  echo "[START] ${name}  →  ${out_dir}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY] python export_annotation_human.py --output_dir ${out_dir} ..."
    return 0
  fi

  mkdir -p "$out_dir"
  echo "[START] $(date -Is)  ${name}" >>"$log_file"

  # Stagger starts so concurrent jobs get different np.random draws.
  sleep $((idx % PARALLEL))

  # Propagate termination to children of this worker shell (python / blender).
  trap 'exit 143' INT TERM

  # Same flags as scripts/render_outdoor.sh; optional --no_front_room skips 3D-FRONT shell.
  extra_args=()
  if [[ "$NO_FRONT_ROOM" -eq 1 ]]; then
    extra_args+=(--no_front_room)
  fi

  if python export_annotation_human.py \
      --output_dir "$out_dir" \
      --rendering --use_gpu --render_erp \
      --scene_root ./data/blender_assets/hdri_plane.blend \
      --floor_texture_root ./data/floor_texture \
      --wall_texture_root ./data/wall_texture \
      --ceiling_texture_root ./data/ceiling_texture \
      --front_scene_root ./data/3d-front/3D-FRONT-TEST-SCENE \
      --num_assets 8 \
      --num_characters 3 \
      --num_frames 100 \
      --exr --export_obj \
      --export_tracking --sampling_points 5000 --sampling_scene_points 2000 --sampling_room_points 2000 \
      "${extra_args[@]}" \
      >>"$log_file" 2>&1; then
    echo "[DONE]  ${name}"
    echo "[DONE]  $(date -Is)  ${name}" >>"$log_file"
    return 0
  else
    local rc=$?
    echo "[FAIL]  ${name} (exit ${rc})  see ${log_file}" >&2
    echo "[FAIL]  $(date -Is)  ${name} exit=${rc}" >>"$log_file"
    return "$rc"
  fi
}

flush_pending() {
  local pid
  local rc
  for pid in "${pending[@]+"${pending[@]}"}"; do
    if [[ "$INTERRUPTED" -eq 1 ]]; then
      break
    fi
    if wait "$pid"; then
      done_count=$((done_count + 1))
    else
      rc=$?
      # 130/143 = interrupted; don't count as render failure.
      if [[ "$rc" -ne 130 && "$rc" -ne 143 && "$INTERRUPTED" -eq 0 ]]; then
        fail_count=$((fail_count + 1))
      fi
    fi
  done
  pending=()
}

round=0
for ((idx = START_IDX; idx <= END_IDX; idx++)); do
  if [[ "$INTERRUPTED" -eq 1 ]]; then
    break
  fi
  if [[ ${#pending[@]} -ge $PARALLEL ]]; then
    round=$((round + 1))
    echo "---- waiting for round ${round} (${#pending[@]} jobs) ----"
    flush_pending
  fi
  # Background job is process-group leader (set -m); PID == PGID.
  run_one_seq "$idx" &
  pending+=($!)
done

if [[ "$INTERRUPTED" -eq 0 && ${#pending[@]} -gt 0 ]]; then
  round=$((round + 1))
  echo "---- waiting for round ${round} (${#pending[@]} jobs) ----"
  flush_pending
fi

if [[ "$INTERRUPTED" -eq 1 ]]; then
  exit 130
fi

echo "============================================================"
echo "Finished. ok≈${done_count}  fail=${fail_count}  logs: ${LOG_DIR}"
echo "============================================================"

if [[ "$fail_count" -gt 0 ]]; then
  exit 1
fi
exit 0
