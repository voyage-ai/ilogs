# make -C ilogs_search -f Makefile -f ../tests/test_row_packets.mk test-row-packets
.PHONY: test-row-packets
test-row-packets: $(B)/libsais.o
	$(CXX) $(CXXFLAGS) -UNDEBUG -Ibuilders ../tests/test_row_packets.cpp $< $(ZSTD)/libzstd.a -lpthread -o $(B)/test_row_packets
	OMP_NUM_THREADS=4 $(B)/test_row_packets
