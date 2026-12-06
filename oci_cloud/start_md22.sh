#!/bin/bash
# Upload the code to the Oracle VM, wait for its setup, run the self-tests, start the MD22 runner.
set -e
cd "$(dirname "$0")/.."
IP=$1
KEY=~/.ssh/oci_lgnn
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes ubuntu@$IP"
until $SSH true 2>/dev/null; do echo "$(date +%H:%M) waiting for SSH"; sleep 20; done
until $SSH "test -f READY -o -f DATA_MISMATCH"; do echo "$(date +%H:%M) waiting for setup (pip + data)"; sleep 30; done
$SSH "cat data_check.txt; ls -la data; test -f READY"
scp -i $KEY -o BatchMode=yes molecular_lgnn.py multi_seed.py oci_cloud/run_md22.py ubuntu@$IP:code/
$SSH "cd code && JAX_PLATFORMS=cpu ../venv/bin/python molecular_lgnn.py smoke 2>&1 | tail -5"
$SSH "mkdir -p out/logs && nohup venv/bin/python code/run_md22.py --poweroff > out/logs/runner.log 2>&1 < /dev/null & sleep 20; cat out/logs/runner.log"
