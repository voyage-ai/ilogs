# make -C ilogs_search -f Makefile -f ../tests/test_compact.mk test-compact
.PHONY: test-compact
test-compact: $(B)/libsais.o
	$(CXX) $(CXXFLAGS) -UNDEBUG -Ibuilders ../tests/test_compact.cpp $< $(ZSTD)/libzstd.a -lpthread -o $(B)/test_compact
	$(B)/test_compact

# Direct builder comparisons without an external index.
.PHONY: test-builders test-sort test-table-builders
test-builders: test-compact test-sort test-table-builders test-shelf
test-sort: $(SAIS)
	$(CXX) $(CXXFLAGS) -UNDEBUG -Ibuilders ../tests/test_sort.cpp builders/ends.cpp $(SAIS) $(ZSTD)/libzstd.a -lpthread -o $(B)/test_sort
	OMP_NUM_THREADS=4 $(B)/test_sort
test-table-builders: | $(B)/libsais.o
	$(CXX) $(CXXFLAGS) -UNDEBUG -Ibuilders ../tests/test_table_builders.cpp $(ZSTD)/libzstd.a -o $(B)/test_table_builders
	$(B)/test_table_builders

.PHONY: test-shelf
test-shelf: | $(B)/libsais.o
	$(CXX) $(CXXFLAGS) -UNDEBUG -I. ../tests/test_shelf.cpp $(ZSTD)/libzstd.a -o $(B)/test_shelf
	@d=$$(mktemp -d) && trap 'rm -rf "$$d"' EXIT && $(B)/test_shelf "$$d/shelf"
