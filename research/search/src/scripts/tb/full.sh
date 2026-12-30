# full.sh: all eight nodes, version 9: in memory over 1, 2, 4 and 8 nodes, the 50 GB alone, on disk, and ripgrep
cd /data20/chandan.singh/fast-search/exp/tb; P=/data20/chandan.singh/fast-search/.venv/bin/python; now() { TZ=America/New_York date +%T; }
N="0:2720904:0 1 2|1:2720905:3 4 5|2:2720906:6 7 8|3:2720907:9 10 11|5:2720909:15 16 17|4:2721008:12 13|6:2721009:18 19|7:2721007:14 20"; ALL=0,1,2,3,4,5,6,7
each() { IFS='|' read -ra A <<< "$N"; for a in "${A[@]}"; do IFS=: read n j k <<< "$a"; "$@"; done; }
up() { m=$1; rm -f out/addr_${m}_*; each start; for i in $(seq 120); do [ $(ls out/addr_${m}_? 2>/dev/null | wc -l) = 8 ] && break; sleep 5; done; echo "$m servers up: $(ls out/addr_${m}_? | wc -l) $(now)"; }
start() { bash serve.sh $n $j $m $PWD/code9 $k; }; client() { srun --overlap --cpu-bind=none --quiet --jobid 2721007 -n1 -c 2 "$@" < /dev/null; }
up ram; client bash askall.sh v9full $ALL; client bash askall.sh v9full 0 0,1 0,1,2,3
echo "== the 50 GB alone, inside node 0"; for i in 1 2 3; do client $P ask.py ram 0 q/q.json out/ask_ram_v9_first.$i.json first | tail -2; done
$P stop.py ram $ALL; sleep 8; up cold; client $P ask.py cold $ALL q/q.json out/ask_cold_v9full.json 100; client $P ask.py cold $ALL q/q_agent.json out/ask_cold_v9full_agent.json; $P stop.py cold $ALL; sleep 5; echo "cold done $(now)"
tr1() { [ -e out/truth_$n.json ] || bash truth.sh $n $j $k & }; each tr1; wait; $P check.py out/ask_ram_v9full_$ALL.3.json q/q.json $(for i in 0 1 2 3 4 5 6 7; do echo out/truth_$i.json; done); echo "full done $(now)"
