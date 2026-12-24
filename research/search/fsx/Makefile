# Builds fsx_build (CLI) and the fsx Python module into $(B)/. libsais is compiled from its source checkout; zstd is the
# static library of its checkout (make -C $(ZSTD)/lib libzstd.a CFLAGS="-O3 -fPIC").
LIBSAIS ?= /data20/chandan.singh/fast-search/src/libsais
ZSTD ?= /data20/chandan.singh/fast-search/src/zstd/lib
PY ?= /data20/chandan.singh/fast-search/.venv/bin/python
CXXFLAGS = -DLIBSAIS_OPENMP $(EXTRA) -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unused-result -I$(LIBSAIS)/include -I$(ZSTD)
B ?= build
LIBCUBWT ?= /data20/chandan.singh/fast-search/src/libcubwt_old
CUDA ?= /usr/local/cuda
SUFFIX := $(shell $(PY) -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")

all: $(B)/fsx_build $(B)/fsx$(SUFFIX) $(B)/fsx_build2 $(B)/fsx_build2_gpu $(B)/fsx_ztext $(B)/fsx_qtab $(B)/fsx_kgram

$(B)/libsais.o: $(LIBSAIS)/src/libsais.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/libsais64.o: $(LIBSAIS)/src/libsais64.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/fsx_build: build.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o
	g++ $(CXXFLAGS) build.cpp $(B)/libsais.o $(B)/libsais64.o $(ZSTD)/libzstd.a -o $@
$(B)/fsx$(SUFFIX): py.cpp query.hpp runs.hpp cache.hpp front.hpp hits.hpp rxpos.hpp regex.hpp rx.hpp rxset.hpp rxk.hpp fuzzy.hpp gate.hpp newest.hpp near.hpp crew.hpp wrank.hpp terms.hpp words.hpp grams.hpp rows.hpp starts.hpp sets.hpp scratch.hpp counts.hpp pool.hpp typos.hpp fsx.hpp events.hpp
	g++ $(CXXFLAGS) -shared -fPIC $$($(PY) -m pybind11 --includes) py.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_build2: build2.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o
	g++ $(CXXFLAGS) build2.cpp $(B)/libsais.o $(B)/libsais64.o $(ZSTD)/libzstd.a -o $@ -lpthread
$(B)/libcubwt.o: cubwt_ext.cu $(LIBCUBWT)/libcubwt.cu
	mkdir -p $(B) && $(CUDA)/bin/nvcc -O3 -arch=sm_90 -I$(LIBCUBWT) -c cubwt_ext.cu -o $@
$(B)/fsx_build2_gpu: build2.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o $(B)/libcubwt.o
	g++ $(CXXFLAGS) -DFSX_GPU -I$(LIBCUBWT) -I$(CUDA)/include build2.cpp $(B)/libsais.o $(B)/libsais64.o $(B)/libcubwt.o $(ZSTD)/libzstd.a -o $@ -L$(CUDA)/lib64 -lcudart -lpthread
$(B)/fsx_ztext: ztext.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) ztext.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_qtab: qtab.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) qtab.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_kgram: kgram.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) kgram.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_heavy: heavy.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) heavy.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_sizes: sizes.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) sizes.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_tdict: tdict.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) tdict.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_compact: compact.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) compact.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_anchor: anchor.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) anchor.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_base: base.cpp fsx.hpp $(B)/libsais64.o
	mkdir -p $(B) && g++ $(CXXFLAGS) base.cpp $(B)/libsais.o $(B)/libsais64.o $(ZSTD)/libzstd.a -o $@
$(B)/fsx_embed: embed.cpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) embed.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_newest: newest.cpp events.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) newest.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_words: words.cpp words.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) words.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_evunique: evunique.cpp events.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) evunique.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_sets: sets.cpp sets.hpp pool.hpp events.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) sets.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_counts: counts.cpp counts.hpp query.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) counts.cpp $(ZSTD)/libzstd.a -ldl -o $@
$(B)/fsx_grams: grams.cpp grams.hpp gate.hpp query.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) grams.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_rows: rows.cpp rows.hpp events.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) rows.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_typos: typos.cpp typos.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) typos.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_starts: starts.cpp starts.hpp rows.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) starts.cpp $(ZSTD)/libzstd.a -o $@
$(B)/fsx_near: near.cpp near.hpp newest.hpp crew.hpp query.hpp rows.hpp fsx.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) near.cpp $(ZSTD)/libzstd.a -ldl -o $@
