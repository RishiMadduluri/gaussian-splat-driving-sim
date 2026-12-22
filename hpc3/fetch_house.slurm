#!/bin/bash
#SBATCH -J fetch_house
#SBATCH -p free
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 1:00:00
#SBATCH -o /pub/%u/driving-sim/logs/%x.%j.out
# Zip-NeRF "alameda" photos (CC BY 4.0): half-size undistorted images and the COLMAP model only
set -eo pipefail
D=/pub/$USER/driving-sim/data; cd $D
wget -q https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/alameda.zip
unzip -qo alameda.zip 'alameda/images_2/*' 'alameda/sparse/*'; rm alameda.zip; ls alameda/images_2 | wc -l
