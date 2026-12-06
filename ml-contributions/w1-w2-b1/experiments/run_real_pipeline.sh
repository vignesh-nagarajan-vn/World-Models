#!/usr/bin/env bash
# The real-data pipeline from the D1 extract to E1 to E3, in order. Paths: EXTRACT holds logs/ and side/
# (aws_extract.py --out, --side-out), PRICES the exchange_prices.py output, SNAP the position snapshots,
# ACT the action panels. STAGE=a runs what needs only the extract, STAGE=fits the action panel and the W2 fits, STAGE=b what also needs the prices,
# STAGE=all (default) both. REPLAY=1 also redoes the W1 replay, the Compound panel and the cascade table,
# which the repository already holds from the authors' own run of the same extract.
set -euo pipefail
cd "$(dirname "$0")/.."
EXTRACT=${EXTRACT:-/home/user/wm-d1-extract}
PRICES=${PRICES:-$EXTRACT/prices}
SNAP=${SNAP:-$EXTRACT/snapshots}
ACT=${ACT:-$EXTRACT/actions}
STAGE=${STAGE:-all}
LOGS=$EXTRACT/logs; SIDE=$EXTRACT/side
step() { echo "== $(date -u +%H:%M:%S) $*"; }

if [ "$STAGE" = all ] || [ "$STAGE" = a ]; then
  if [ "${REPLAY:-0}" = 1 ]; then
    step "W1 replay (feed timeline, liquidation match, position panel)";  python experiments/run_w1_real_replay.py --logs "$LOGS"
    step "Compound panel";                                                 python experiments/run_compound_panel.py --logs "$LOGS"
    step "real cascades";                                                  python experiments/run_real_cascades.py
  fi
  step "DEX daily and hourly panels";                                    python experiments/build_dex_panel.py --side "$SIDE"; python experiments/build_dex_hourly.py --side "$SIDE"
  step "position snapshots (targets of the saved index)";                python experiments/run_position_snapshots.py --logs "$LOGS" --index experiments/results/position_snapshots/snapshots_index.json --out "$SNAP"
  step "action panel (collateral asset, history fields)";                python experiments/run_action_panel.py --logs "$LOGS" --out "$ACT"
fi
if [ "$STAGE" = fits ]; then
  step "action panel (collateral asset, history fields)";                python experiments/run_action_panel.py --logs "$LOGS" --out "$ACT"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = a ] || [ "$STAGE" = fits ]; then
  step "W2 borrower: history features, the documented K grid, rolling yearly fits; dense and none arms at the chosen K"
  python experiments/run_w2_borrower_real.py --actions "$ACT" --history --rolling --k-grid 1,2,3,4,6
  for P in aave_v2 compound_v2; do
    K=$(python -c "import json;print([r for r in json.load(open('experiments/results/w2_real/w2_borrower_real_history.json')) if r['protocol']=='$P'][0]['chosen_K'])")
    python experiments/run_w2_borrower_real.py --actions "$ACT" --history --rolling --gate dense --k-grid "$K" --protocol "$P"
    python experiments/run_w2_borrower_real.py --actions "$ACT" --history --rolling --gate none  --k-grid "$K" --protocol "$P"
  done
  step "W2 liquidator with slippage";                                    python experiments/run_w2_liquidator_real.py --actions "$ACT"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = b ]; then
  step "W2 arbitrageur and price process";                               python experiments/run_w2_arb_price_real.py --prices "$PRICES"
  step "real maps with exchange depth";                                  python experiments/run_real_maps.py --snapshots "$SNAP" --dex experiments/results/dex_panel/dex_daily.csv.gz --depth "$PRICES/depth_daily.csv.gz"
  step "E3";                                                             python experiments/run_real_e3.py --snapshots "$SNAP" --prices "$PRICES" --actions "$ACT"
  step "E2";                                                             python experiments/run_real_e2.py --snapshots "$SNAP" --prices "$PRICES" --actions "$ACT"
  step "E1";                                                             python experiments/run_real_e1.py --snapshots "$SNAP" --prices "$PRICES" --actions "$ACT"
fi
step "done"
