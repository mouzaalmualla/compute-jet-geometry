#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CONFIG_FILE"
  exit 1
fi

CONFIG_FILE="$1"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Error: config file not found: $CONFIG_FILE"
  exit 1
fi

CONFIG_ABS="$(readlink -f "$CONFIG_FILE")"
CONFIG_BASENAME="$(basename "$CONFIG_ABS")"
CONFIG_STEM="${CONFIG_BASENAME%.config}"

# -------------------------------------------------------------------
# If not already inside a SLURM job, source config and submit self
# -------------------------------------------------------------------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  source "$CONFIG_ABS"

  mkdir -p slurm/output slurm/logs

  JOB_NAME="radcurv_${CONFIG_STEM}"

  sbatch \
    --job-name="$JOB_NAME" \
    --output="slurm/output/${CONFIG_STEM}_%A_%a.out" \
    --error="slurm/logs/${CONFIG_STEM}_%A_%a.err" \
    --array="$SBATCH_ARRAY" \
    --cpus-per-task="$SBATCH_CPUS_PER_TASK" \
    --mem="$SBATCH_MEM" \
    --time="$SBATCH_TIME" \
    --partition="$SBATCH_PARTITION" \
    "$0" "$CONFIG_ABS"

  exit 0
fi

# -------------------------------------------------------------------
# Running inside SLURM: source config and execute
# -------------------------------------------------------------------
source "$CONFIG_ABS"

source ~/anaconda3/bin/activate "$CONDA_ENV"

mkdir -p "$OUT_DIR" "$PLOT_DIR" slurm/output slurm/logs

# phi (deg), for logging/filenames only -- make_rad_curvature.py computes the
# actual sweep internally from --phi-index/--n-phi.
PHI_INT=$(python - <<EOF
n_phi = int("${N_PHI}")
task_id = int("${SLURM_ARRAY_TASK_ID}")
phi = task_id * 180.0 / max(n_phi - 1, 1)
if abs(phi - round(phi)) < 1e-10:
    print(int(round(phi)))
else:
    print(f"{phi:.6f}".rstrip("0").rstrip("."))
EOF
)

# 2D-alignment PCA axis: PCA_AXIS_DEFAULT unless this task's index is listed
# in PCA_AXIS_MINOR_INDICES.
PCA_AXIS="$PCA_AXIS_DEFAULT"

for idx in "${PCA_AXIS_MINOR_INDICES[@]}"; do
  if [[ "$SLURM_ARRAY_TASK_ID" == "$idx" ]]; then
    PCA_AXIS="minor"
    break
  fi
done

echo "DEBUG: CONFIG=${CONFIG_STEM}"
echo "DEBUG: using 2D PCA axis = ${PCA_AXIS}"
echo "phi-sweep: snap=${SNAP_TAG}, phi_index=${SLURM_ARRAY_TASK_ID}, phi_deg=${PHI_INT}"
echo "Starting on $(hostname) at $(date)"

OUT_FILE="${OUT_DIR}/rad_curvature_PHI${PHI_INT}.csv"
PLOT_FILE="${PLOT_DIR}/rad_curvature_PHI${PHI_INT}.png"

EXTRA_ARGS=()

if [[ "${SWITCH_PCA_90DEG,,}" =~ ^(true|1|yes)$ ]]; then
  EXTRA_ARGS+=(--switch-pca-90deg)
fi

if [[ "${USE_MINOR_AXIS_3D,,}" =~ ^(true|1|yes)$ ]]; then
  EXTRA_ARGS+=(--use-minor-axis-3d)
fi

if [[ "${DO_MANUAL_PCA,,}" =~ ^(true|1|yes)$ ]]; then
  EXTRA_ARGS+=(--do-manual-pca)
fi

if [[ "${LIMIT_RCUT,,}" != "false" ]]; then
  EXTRA_ARGS+=(--LIMIT-RCUT "$LIMIT_RCUT")
fi

python "$PY_SCRIPT" \
  --snap-file "$SNAP_FILE" \
  --phi-index "$SLURM_ARRAY_TASK_ID" \
  --n-phi "$N_PHI" \
  --R-pca3d-mpc "$RPCA3D_MPC" \
  --north "$NORTH_X" "$NORTH_Y" "$NORTH_Z" \
  --width-Mpc "$WIDTH_MPC" \
  --disk-radius-Mpc "$DISK_RADIUS_MPC" \
  --disk-height-Mpc "$DISK_HEIGHT_MPC" \
  --align-mode "$ALIGN_MODE" \
  --cf-power "$CF_POWER" \
  --pca-axis "$PCA_AXIS" \
  --R-pca-mpc "$RPCA_MPC" \
  --R-cut-mpc "$RCUT_MPC" \
  --half-peak-frac "$HALF_PEAK_FRAC" \
  --min-valid-pix "$MIN_VALID_PIX" \
  --out-file "$OUT_FILE" \
  --plot-file "$PLOT_FILE" \
  "${EXTRA_ARGS[@]}"

echo "Finished at $(date)"