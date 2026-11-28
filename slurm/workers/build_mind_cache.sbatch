#!/bin/bash
#SBATCH --job-name=hp3_mind
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Builds the 2 m, 6-channel MIND cache (hybrid.mind_pass, v7.4 candidate) next to an existing map's 1 m mosaic.
# geolocate.py prepare builds it too when the config has hybrid.mind_pass; this job adds it to maps built before.
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/build_mind_cache.sbatch <map name>
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"
NAME=${1:?map name, e.g. pokhran}
M=$HP3/maps/$NAME/mosaic_1m.tif
[ -f "$M" ] || { echo "ERROR: $M missing"; exit 3; }
J=$HP3/maps/$NAME/mosaic_1m_mind_2m_6.json
[ -f "$J" ] && { echo "MIND cache already built: $J"; exit 0; }
T0=$(date +%s)
python -c "from src.geoloc.refmap import build_feature_cache; print(build_feature_cache('$M', res=2.0, n_orient=6, desc='mind'))"
[ -f "$J" ] || { echo "ERROR: $J not written"; exit 4; }
echo "MIND cache built in $(( ($(date +%s) - T0) / 60 )) min: $J"
