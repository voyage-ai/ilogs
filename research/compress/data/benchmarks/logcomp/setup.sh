#!/bin/bash
# Fetch and build the log-specific compressors of data/benchmarks/logcomp_bench.py under /data20/chandan.singh/tools/<tool>/.
# Each clone stays in its own directory and is run with paths passed as arguments. No root needed: 7-Zip, PCRE2 and the Boost
# headers are built or unpacked from source next to the tools.
set -eu
T=/data20/chandan.singh/tools; mkdir -p $T $T/bin; cd $T
clone() { mkdir -p $1; [ -d $1/src ] || git clone -q https://github.com/$2 $1/src; git -C $1/src checkout -q $3; }
clone logzip logpai/logzip e3663520d609020d0cf0fe74917b65f9086c1a6f
clone logreducer THUBear-wjy/LogReducer 40005419022c02454eca7b027d76b99b3dfad543
clone logshrink IntelligentDDS/LogShrink 59ce49434eec06c709c7e16027a46214a6c37961
clone denum gaiusyu/Denum a3a697564e378643461e27ab92ea44b098424c35
clone loglite benzhaotang/LogLite 68f851ef673ac6fa45f26513df08613151624bd2
clone logparser logpai/logparser d9d4180784cde9afef990eeeb458591011933f9b   # Drain templates for Logzip
# 7-Zip 24.09 (LogReducer and LogShrink call 7z / 7za; the papers used p7zip 16.02)
mkdir -p 7zip/src && cd 7zip && curl -sL -o 7zip-24.09.tar.gz https://github.com/ip7z/7zip/archive/refs/tags/24.09.tar.gz && tar -xzf 7zip-24.09.tar.gz -C src
(cd src/7zip-24.09/CPP/7zip/Bundles/Alone2 && make -j16 -f makefile.gcc) && cp src/7zip-24.09/CPP/7zip/Bundles/Alone2/_o/7zz $T/bin/ && ln -sf 7zz $T/bin/7z && ln -sf 7zz $T/bin/7za
cd $T && mkdir -p pcre2 && cd pcre2 && curl -sL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.44/pcre2-10.44.tar.gz | tar -xz
(cd pcre2-10.44 && ./configure --prefix=$T/pcre2/install --disable-shared && make -j16 && make install)
cd $T && mkdir -p boost && cd boost && curl -sL https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.gz | tar -xz boost_1_86_0/boost
# LogReducer and LogShrink: their makefiles (no -O flags, as shipped)
(cd $T/logreducer/src && make) && (cd $T/logshrink/src/python_compression/parser && make)
# LogShrink decoder fix: an empty load_failed / match_failed log was read as one empty line (assertion in restore.py)
git -C $T/logshrink/src apply /data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/logcomp/logshrink_restore_empty.patch
# Denum: README command; -lboost_iostreams dropped (nothing in denum_compress.cpp uses it)
mkdir -p $T/denum/build && g++ -O3 -std=c++17 -o $T/denum/build/denum_compress $T/denum/src/denum_compress.cpp -I$T/pcre2/install/include -L$T/pcre2/install/lib -lpthread -lpcre2-8
# LogLite: README command (g++ 11 here); constants.h includes <c++/10/new>, which a shim maps to <new>; only boost headers are used
cd $T/loglite && mkdir -p build shim/c++/10 && echo '#include <new>' > shim/c++/10/new
for v in b B; do g++ -Ofast -march=native -g src/LogLite-$v/src/compress/*.cc src/LogLite-$v/src/common/*.cc src/LogLite-$v/src/tools/*.cc \
  -I shim -I src/LogLite-$v/src -I $T/boost/boost_1_86_0 -o build/xorc-cli-$v -mavx512f; done
# Python 3.10 venv (Python 3.8 would load the stdlib 'parser' module instead of LogReducer's parser.py)
uv venv -p 3.10 /data20/chandan.singh/venvs/logcomp
VIRTUAL_ENV=/data20/chandan.singh/venvs/logcomp uv pip install "pandas==1.4.2" "numpy<1.24" "scipy==1.7.3" "scikit-learn==1.2.2" \
  python-Levenshtein textdistance==4.2.1 tqdm==4.64.0 regex pyppmd six
# LogLite "large dataset" builds (constants.h's commented values, used when the default build crashes on an input)
cd $T/loglite && for v in b B; do rm -rf large-$v && cp -r src/LogLite-$v large-$v; done
sed -i 's/STREAM_ENCODER_COUNT = 13;/STREAM_ENCODER_COUNT = 13 + 8;/; s/ORIGINAL_LENGTH_COUNT = 15;/ORIGINAL_LENGTH_COUNT = 15 + 8;/' large-b/src/common/constants.h
sed -i 's/HEAD_BIT_LEN = 8;/HEAD_BIT_LEN = 8 + 8;/; s/ORIGINAL_LENGTH_COUNT = 15;/ORIGINAL_LENGTH_COUNT = 15 + 8;/' large-B/src/common/constants.h
for v in b B; do g++ -Ofast -march=native -g large-$v/src/compress/*.cc large-$v/src/common/*.cc large-$v/src/tools/*.cc \
  -I shim -I large-$v/src -I $T/boost/boost_1_86_0 -o build/xorc-cli-$v-large -mavx512f; done
# Lossless-fix trees for the "fix" tweak (logcomp_bench.py --tweak fix): a clean copy of each clone with the bench patch
# (logshrink_lossless.patch already includes logshrink_restore_empty.patch), built with the shipped makefiles
B=/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/logcomp
for t in logreducer logshrink; do rm -rf $T/$t/fix && cp -r $T/$t/src $T/$t/fix && git -C $T/$t/fix checkout -q -- . && git -C $T/$t/fix apply $B/${t}_lossless.patch; done
(cd $T/logreducer/fix && make) && (cd $T/logshrink/fix/python_compression/parser && make)
