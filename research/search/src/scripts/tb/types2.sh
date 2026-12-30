cd /data20/chandan.singh/fast-search/exp/tb/code9; O=../out; B=/scratch/$USER/fast-search/tb; P=/data20/chandan.singh/fast-search/.venv/bin/python
export ILOGS_PCRE2=/data20/chandan.singh/fast-search/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=build ILOGS_BIN=build
ls $B/seg_?/* | xargs -P 32 -n 1 dd of=/dev/null bs=16M status=none if= 2>/dev/null; ls $B/seg_[012]/* | xargs -P 32 -I{} dd if={} of=/dev/null bs=16M status=none; free -g | sed -n 2p; TZ=America/New_York date +%T
for i in 1 2; do numactl --interleave=all $P scripts/bench_types.py $B/seg_0 /data20/chandan.singh/fast-search/data/alog/queries_grep.json $O/types_3seg.$i.json 300 > $O/types_3seg.$i.txt 2>&1; echo "three pass $i $? $(TZ=America/New_York date +%T)"; free -g | sed -n 2p; done
