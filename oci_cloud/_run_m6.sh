#!/bin/bash
# Train M6 for each seed given ("seed:cores" pairs) with the Kaggle copy in float32,
# evaluate (run_study.py does both), mark DONE, then power off after 30 minutes
# so the desktop can make its final copy.
cd ~/code
for pair in "$@"; do
  seed=${pair%%:*}; cores=${pair#*:}
  ( JAX_PLATFORMS=cpu taskset -c $cores ../venv/bin/python run_study.py ~/data/md22_Ac-Ala3-NHMe.npz ~/out/s$seed \
      --family MD22 --params 50000 --steps 20000 --batch 8 --models M6 --seeds $seed \
      --platform cpu --precision float32 --workers 1 > ~/out/logs/s$seed.runner.log 2>&1
    touch ~/out/s$seed/DONE ) &
done
wait
sleep 1800
sudo poweroff
