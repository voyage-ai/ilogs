# Builds fsx_build (CLI) and the fsx Python module into $(B)/. libsais is compiled from its source checkout.
LIBSAIS ?= /data20/chandan.singh/fast-search/src/libsais
PY ?= /data20/chandan.singh/fast-search/.venv/bin/python
CXXFLAGS = -DLIBSAIS_OPENMP -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unused-result -I$(LIBSAIS)/include
B ?= build
LIBCUBWT ?= /data20/chandan.singh/fast-search/src/libcubwt_old
CUDA ?= /usr/local/cuda
SUFFIX := $(shell $(PY) -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")

all: $(B)/fsx_build $(B)/fsx$(SUFFIX) $(B)/fsx_build2 $(B)/fsx_build2_gpu

$(B)/libsais.o: $(LIBSAIS)/src/libsais.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/libsais64.o: $(LIBSAIS)/src/libsais64.c
	mkdir -p $(B) && gcc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -I$(LIBSAIS)/include -c $< -o $@
$(B)/fsx_build: build.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o
	g++ $(CXXFLAGS) build.cpp $(B)/libsais.o $(B)/libsais64.o -o $@
$(B)/fsx$(SUFFIX): py.cpp fsx.hpp
	g++ $(CXXFLAGS) -shared -fPIC $$($(PY) -m pybind11 --includes) py.cpp -o $@
$(B)/fsx_build2: build2.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o
	g++ $(CXXFLAGS) build2.cpp $(B)/libsais.o $(B)/libsais64.o -o $@ -lpthread
$(B)/libcubwt.o: cubwt_ext.cu $(LIBCUBWT)/libcubwt.cu
	mkdir -p $(B) && $(CUDA)/bin/nvcc -O3 -arch=sm_90 -I$(LIBCUBWT) -c cubwt_ext.cu -o $@
$(B)/fsx_build2_gpu: build2.cpp fsx.hpp $(B)/libsais.o $(B)/libsais64.o $(B)/libcubwt.o
	g++ $(CXXFLAGS) -DFSX_GPU -I$(LIBCUBWT) -I$(CUDA)/include build2.cpp $(B)/libsais.o $(B)/libsais64.o $(B)/libcubwt.o -o $@ -L$(CUDA)/lib64 -lcudart -lpthread
