# full_fw.sh: the FineWeb terabyte: strings from 21 segments, in memory over 1, 2, 4 and 7 nodes, one segment alone, on disk, and ripgrep
cd /data20/chandan.singh/fast-search/exp/tb; P=/data20/chandan.singh/fast-search/.venv/bin/python; now() { TZ=America/New_York date +%T; }; ALL=0,1,2,3,5,6
$P - <<'PY'
import json,glob,random
g=random.Random(0); a=[x for f in sorted(glob.glob("out/fwq_*.json")) for x in json.load(open(f))]; out=[]
for t in sorted({x["set"] for x in a}): v=[x for x in a if x["set"]==t]; g.shuffle(v); out+=v[:1000]
json.dump(out,open("q/fw.json","w")); print({t:sum(x["set"]==t for x in out) for t in {x["set"] for x in out}})
PY
declare -A J; while read a i j; do J[$i]=$j; done < <(squeue -u $USER -h -n ilal02-fw -t R -O "ArrayJobID:10,ArrayTaskID:6,JobID:10")
up() { rm -f out/addr_$1_*; for n in 0 1 2 3 5 6; do bash serve_fw.sh $n ${J[$n]} $1 $PWD/code9 $((3*n+1)) $((3*n+2)) $((3*n+3)); done; for i in $(seq 120); do [ $(ls out/addr_$1_? 2>/dev/null | wc -l) = 6 ] && break; sleep 5; done; echo "$1 servers up: $(ls out/addr_$1_? | wc -l) $(now)"; }
c() { srun --overlap --cpu-bind=none --quiet --jobid ${J[6]} -n1 -c 2 "$@" < /dev/null; }
mem() { for n in 0 1 2 3 5 6; do srun --overlap --quiet --jobid ${J[$n]} -n1 -c1 bash -c "free -g | sed -n 2p" < /dev/null; done; }
up ram; sed 's|q/q.json|q/fw.json|; s|ask_ram_|fw_ram_|' askall.sh > askall_fw.sh; c bash askall_fw.sh v9 $ALL; c bash askall_fw.sh v9 0 0,1 0,1,2,3
mem; for i in 1 2 3; do echo "== one segment alone"; c $P ask.py ram 0 q/fw.json out/fw_ram_first.$i.json first | tail -2; done; $P stop.py ram $ALL; sleep 8
up cold; c $P ask.py cold $ALL q/fw.json out/fw_cold.json 100; $P stop.py cold $ALL; sleep 5; mkdir -p out/tb_truth; mv out/truth_?.json out/tb_truth/ 2>/dev/null
for n in 0 1 2 3 5 6; do TB=fw QF=q/fw.json bash truth.sh $n ${J[$n]} $((3*n+1)) $((3*n+2)) $((3*n+3)) & done; wait; $P check.py out/fw_ram_v9_$ALL.3.json q/fw.json out/truth_{0,1,2,3,5,6}.json; echo "full done $(now)"
