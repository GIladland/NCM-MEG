#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
observed=$(sha256sum artifacts/NCM-103/resume.pt)
[[ ${observed%% *} == "${NCM_PREFIX_RESUME_SHA256:?missing sealed checkpoint hash}" ]]
export NCM_OVERNIGHT_ID=NCM-103 NCM_OVERNIGHT_END_EPOCH=5
exec bash submit-jobs/overnight_content20.sbatch
