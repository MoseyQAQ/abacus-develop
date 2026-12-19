#!/bin/bash
#SBATCH --job-name=hse06
#SBATCH --partition=4V100,16V100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=../../../slurm-log/slurm-%j.out
#SBATCH --gpus-per-node=1
#SBATCH --qos=rush-1o2gpu

set -eo pipefail
[[ $SLURM_NTASKS =~ ^(1|2|4|8)$ && $SLURM_NTASKS == "$SLURM_GPUS_ON_NODE" ]] || exit 2
export PATH=/usr/bin:/bin LD_LIBRARY_PATH='' LD_PRELOAD=''
source /etc/profile.d/lmod.sh
module purge
module load abacus/3.11.0-beta15-auto
source /opt/sai/runtime/mps_mapping.d/${SLURM_JOB_PARTITION}.bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
export SLURM_EXPORT_ENV=ALL
export OMPI_MCA_plm_slurm_args=--external-launcher PRTE_MCA_plm_slurm_args=--external-launcher
set -u

exe=${1:-$(command -v abacus)}
hostname
echo "$exe"
"$exe" --version
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv
nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory --format=csv -lms 100 > memory.csv &
monitor=$!
status=0
/usr/bin/time -f 'wall_s=%e max_rss_kb=%M exitcode=%x' mpirun -np "$SLURM_NTASKS" \
    -x CUDA_VISIBLE_DEVICES --map-by "$MAP_OPT" --bind-to core --report-bindings "$exe" > abacus.log 2>&1 || status=$?
kill "$monitor" || true
wait "$monitor" || true
tail -15 abacus.log
exit "$status"
