#!/bin/bash
# The sealed test: every run, once.   hidden_test.sh fit|apply|trees|score WORK_DIR STEPS_2025.npz [FILES...]
#   fit    WORK STEPS_2025       fits every model on 2025 (three at a time, attention models on a core of their own)
#   trees  WORK STEPS_2025 GROUP_FILES...      boosted trees and log-linear regression, fitted on 2025 and applied
#   apply  WORK STEPS_2025 GROUP_FILES...      applies every fitted model. Files are named A0.npz, B0.npz, C0.npz, ...
#   score  WORK STEPS_2025 GROUP_FILES...      scores and intervals
set -u; here=$(cd "$(dirname "$0")" && pwd); what=$1; W=$2; D=$3; shift 3; F0=${F0:-2025-05-25}; FS=${FS:-2025-12-01}; F1=${F1:-2026-01-01}; S0=${S0:-2026-01-01}; S1=${S1:-2027-01-01}; P=${P:-3}; ONLY=${ONLY:-.}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1; mkdir -p $W/fit $W/scores; skip() { [ -f "$1" ] || echo run; }
runs() {   # script, dir, first hour with loss, arguments
for s in 0 1 2; do for m in calm all; do echo "hidden.py main $F0 ours $m $s"; done; done
for s in 0 1 2; do echo "hidden.py main $F0 gru all $s lr=.012"; echo "hidden.py main $F0 gru calm $s lr=.0015"; done
echo "hidden.py main $F0 nomem calm 0"; echo "hidden.py main $F0 nomem all 0"
for a in fresh nospeed noadapt nocap nocorrect; do echo "hidden.py ablation $F0 ours-$a all 0"; done
echo "hidden.py short $FS ours calm 0"; echo "hidden.py short $FS ours all 0"; echo "hidden.py short $FS gru calm 0"; echo "hidden.py short $FS gru all 0"; echo "hidden.py short $FS ssm all 0 lr=.0015 ep=48"
echo "hidden.py long $F0 ours calm 0 hz=12"; echo "hidden.py long $F0 ours all 0 hz=12"; echo "hidden.py long $F0 gru calm 0 lr=.0015 hz=12"; echo "hidden.py long $F0 gru all 0 lr=.012 hz=12"; echo "hidden.py long $F0 ssm all 0 lr=.0015 hz=12"
for s in 0 1 2; do for m in calm all; do echo "hidden.py main $F0 ssm $m $s lr=.0015"; done; done
}
attn() { for n in transformer fpa; do for m in all calm; do echo "hidden_attn.py main $F0 $n $m 0 lr=.001 ep=3"; done; done; }
go() { grep -E "$ONLY" | while read -r sc dir f n m s rest; do echo "$here/$sc $D $f $F1 $S0 $S1 $n $m $s $W/fit/$dir quiet=1${rest:+ $rest}"; done; }
case $what in
 fit) (attn | go | xargs -r -P 1 -L 1 nice -n 5 python3 -W ignore) & runs | go | xargs -r -P $P -L 1 nice -n 5 python3 -W ignore; wait;;
 trees) a=""; for f in "$@"; do a="$a $f $W/scores/main/$(basename $f .npz)"; done; python3 -W ignore $here/hidden_trees.py $D $F0 $F1 $S0 $S1 $W/scores/unused $a quiet;;
 apply) for f in "$@"; do g=$(basename $f .npz); echo "$f $S0 $S1 $W/fit/main $W/scores/main/$g"; echo "$f $S0 $S1 $W/fit/ablation $W/scores/ablation/$g"; [ ${g:0:1} = A ] && { echo "$f $S0 $S1 $W/fit/short $W/scores/short/$g"; echo "$f $S0 $S1 $W/fit/long $W/scores/long/$g hz=12"; }; done | xargs -r -P $P -L 1 nice -n 5 python3 -W ignore $here/hidden_apply.py;;
 score) for t in main short long ablation; do a=""; for G in A B C; do l=""; for f in "$@"; do g=$(basename $f .npz); [ ${g:0:1} = $G ] && [ -d $W/scores/$t/$g ] && l="$l,$g"; done; [ -n "$l" ] && a="$a $G=${l:1}"; done; echo "== $t"; python3 -W ignore $here/hidden_score.py $W/scores/$t $W/$t.json $a; done;;
esac
