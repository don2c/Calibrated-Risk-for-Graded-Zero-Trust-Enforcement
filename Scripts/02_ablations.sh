#!/usr/bin/env bash
# Ablation study and window-size sensitivity (Figure 5b-c, Sections 7.2-7.3). Seed 0. Needs 01_htta_main.sh.
source scripts/common.sh
# PLE model without the temporal level (Level 1 only)
htta --ds unsw --tag pleW1 --ple 16 --W 1 --reuse_enc ple
htta --ds ddos --tag pleW1 --ple 16 --W 1 --reuse_enc ple
# linear-token model and the ablations applied to it
htta --ds unsw --tag full --ep1 4 --ep2 5
htta --ds ddos --tag full
for W in 1 4 8 32; do
  htta --ds unsw --tag W$W --W $W --reuse_enc full --ep2 5
  htta --ds ddos --tag W$W --W $W --reuse_enc full
done
htta --ds unsw --tag nodecay --nodecay --reuse_enc full --ep2 5
htta --ds ddos --tag nodecay --nodecay --reuse_enc full
htta --ds ddos --tag nowce --nowce                 # not run on UNSW-NB15 (shown as n/a in Figure 4c)
htta --ds unsw --tag flat --flat --ep1 4 --ep2 5
htta --ds ddos --tag flat --flat
htta --ds unsw --tag flatW1 --flat --W 1 --reuse_enc flat
htta --ds ddos --tag flatW1 --flat --W 1 --reuse_enc flat
