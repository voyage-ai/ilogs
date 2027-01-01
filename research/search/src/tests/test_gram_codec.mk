# make -C ilogs_search -f Makefile -f ../tests/test_gram_codec.mk test-gram-codec
.PHONY: test-gram-codec
test-gram-codec:
	mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -UNDEBUG ../tests/test_gram_codec.cpp $(ZSTD)/libzstd.a -lpthread -o $(B)/test_gram_codec
	OMP_NUM_THREADS=4 $(B)/test_gram_codec
