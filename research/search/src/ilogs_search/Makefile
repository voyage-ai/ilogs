# Builds the Python module (ilogs_search.<suffix>.so) and one builder program per index file into $(B)/.
#   make -C ilogs_search                     everything
#   make -C ilogs_search B=build_x module       only the Python module, into ilogs_search/build_x
# libsais is compiled from its source; zstd is the static library of its checkout
# (make -C $(ZSTD) libzstd.a CFLAGS="-O3 -fPIC").
LIBSAIS ?= /data20/chandan.singh/fast-search/src/libsais
ZSTD ?= /data20/chandan.singh/fast-search/src/zstd/lib
PY ?= /data20/chandan.singh/fast-search/.venv/bin/python
B ?= build
CXXFLAGS = -DLIBSAIS_OPENMP $(EXTRA) -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unused-result -I. \
           -I$(LIBSAIS)/include -I$(ZSTD)
SUFFIX := $(shell $(PY) -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
HEADERS := $(wildcard *.hpp builders/*.hpp audit/*.hpp core/*.hpp index/*.hpp query/*.hpp query/*/*.hpp python/*.hpp)
# ilogs_build2 writes the text index; the others add one index file each (ilogs_search/builders/add.py runs them in order)
PROGRAMS := build2 qtab anchor heavy compact embed ztext words grams rows sets shapes totals typos patterns route base peaks open ranks check
SAIS := $(B)/libsais.o $(B)/libsais64.o

all: module $(PROGRAMS:%=$(B)/ilogs_%) $(B)/ilogs_scores.so $(B)/ilogs_logs$(SUFFIX)
module: $(B)/ilogs_search$(SUFFIX)

$(B)/libsais.o: $(LIBSAIS)/src/libsais.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/libsais64.o: $(LIBSAIS)/src/libsais64.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/ilogs_search$(SUFFIX): py.cpp $(HEADERS)
	mkdir -p $(B) && g++ $(CXXFLAGS) -shared -fPIC $$($(PY) -m pybind11 --includes) py.cpp $(ZSTD)/libzstd.a -o $@
# prepare.py and fields.py load it
$(B)/ilogs_logs$(SUFFIX): builders/logs.cpp core/types.hpp
	mkdir -p $(B) && g++ $(CXXFLAGS) -shared -fPIC $$($(PY) -m pybind11 --includes) builders/logs.cpp -o $@
# the two programs that sort suffixes link libsais
$(B)/ilogs_build2 $(B)/ilogs_base: $(B)/ilogs_%: builders/%.cpp builders/ends.cpp $(HEADERS) $(SAIS)
	g++ $(CXXFLAGS) $< builders/ends.cpp $(SAIS) $(ZSTD)/libzstd.a -o $@ -lpthread
# scores.py loads it: Python there is that of the ilogs package, so it is no Python module
$(B)/ilogs_scores.so: builders/scores.cpp $(HEADERS)
	mkdir -p $(B) && g++ $(CXXFLAGS) -shared -fPIC $< $(ZSTD)/libzstd.a -o $@
$(B)/ilogs_%: builders/%.cpp builders/ends.cpp $(HEADERS)
	mkdir -p $(B) && g++ $(CXXFLAGS) $< builders/ends.cpp $(ZSTD)/libzstd.a -ldl -o $@
.PHONY: all module
