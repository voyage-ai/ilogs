# Builds the Python module (fsx.<suffix>.so) and one builder program per index file into $(B)/.
#   make -C fsx                        everything
#   make -C fsx B=build_x module       only the Python module, into fsx/build_x
# libsais is compiled from its source; zstd is the static library of its checkout
# (make -C $(ZSTD) libzstd.a CFLAGS="-O3 -fPIC").
LIBSAIS ?= /data20/chandan.singh/fast-search/src/libsais
ZSTD ?= /data20/chandan.singh/fast-search/src/zstd/lib
PY ?= /data20/chandan.singh/fast-search/.venv/bin/python
B ?= build
CXXFLAGS = -DLIBSAIS_OPENMP $(EXTRA) -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unused-result -I. \
           -I$(LIBSAIS)/include -I$(ZSTD)
SUFFIX := $(shell $(PY) -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
HEADERS := $(wildcard *.hpp audit/*.hpp core/*.hpp index/*.hpp query/*.hpp query/*/*.hpp python/*.hpp)
# fsx_build2 writes the text index; the others add one index file each (fsx/add.py runs them in order)
PROGRAMS := build2 qtab anchor heavy compact embed ztext words grams rows near starts sets shapes counts typos patterns evunique base
SAIS := $(B)/libsais.o $(B)/libsais64.o

all: module $(PROGRAMS:%=$(B)/fsx_%)
module: $(B)/fsx$(SUFFIX)

$(B)/libsais.o: $(LIBSAIS)/src/libsais.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/libsais64.o: $(LIBSAIS)/src/libsais64.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/fsx$(SUFFIX): py.cpp $(HEADERS)
	mkdir -p $(B) && g++ $(CXXFLAGS) -shared -fPIC $$($(PY) -m pybind11 --includes) py.cpp $(ZSTD)/libzstd.a -o $@
# the two programs that sort suffixes link libsais
$(B)/fsx_build2 $(B)/fsx_base: $(B)/fsx_%: %.cpp $(HEADERS) $(SAIS)
	g++ $(CXXFLAGS) $< $(SAIS) $(ZSTD)/libzstd.a -o $@ -lpthread
$(B)/fsx_%: %.cpp $(HEADERS)
	mkdir -p $(B) && g++ $(CXXFLAGS) $< $(ZSTD)/libzstd.a -ldl -o $@
.PHONY: all module
