#!/usr/bin/env bash
# 2026-12-18: when the running pipeline (post_sft_20261215_s1g4.sh) ends after stage 1, start post_sft_20261218_ddp4.sh, which runs stage 2 and MCMC fine-tuning on 4 GPUs.
#   The STOP marker makes the old script exit before stage 2. If it ended with a storage error, the new script also resumes stage 1 from latest.
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
P=results/nusc_pipeline; OLD=$1; H=$P/handover.log
log(){ echo "[$(date '+%F %T')] $*" >> $H; }
touch $P/STOP; log "start pid $$, waiting for $OLD"
while kill -0 $OLD 2>/dev/null; do sleep 10; done
if [ ! -f $P/markers/stage1.done ]; then
  if grep -qE "Disk quota exceeded|No space left" $(ls -t results/hipad_nusc_c2final_v4hs2_stage1_ddp4/train_stdout_*.log | head -3) $P/watcher_s1g4.out 2>/dev/null || ! [ -s $P/PIPE_FAIL ]; then log "old pipeline ended before stage 1 was complete - resuming with the new script"
  else log "old pipeline failed for another reason: $(cat $P/PIPE_FAIL)"; exit 1; fi
fi
rm -f $P/STOP; [ -f $P/PIPE_FAIL ] && mv $P/PIPE_FAIL $P/PIPE_FAIL.$(date +%m%d_%H%M)
log "starting post_sft_20261218_ddp4.sh"; exec bash scripts/nusc_pipeline/post_sft_20261218_ddp4.sh > $P/watcher_ddp4.out 2>&1
