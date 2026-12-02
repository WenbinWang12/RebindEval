#!/bin/bash
# Start panel 2 once the iGSM panel-1 retry has released its GPUs. Written as a file and launched
# with setsid: an inline `pgrep -f retry_igsm2` would match the ssh command line carrying it.
set -u
while pgrep -f '[r]etry_igsm2.sh' > /dev/null; do sleep 60; done
sleep 20
exec bash /tmp/run_panel2_v2.sh
