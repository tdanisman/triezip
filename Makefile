# Linux / macOS build (g++ or clang++ with OpenMP). On Windows use build.bat (MSVC).
# ncdknn and vpknn load the system zlib (libz.so.1) at run time.
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -fopenmp -Wall -Wno-unused-result

all: bin/zmknn bin/ncdknn bin/vpknn

bin:
	mkdir -p bin

bin/zmknn: src/zmknn.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/ncdknn: src/ncdknn.cpp | bin
	$(CXX) $(CXXFLAGS) -Ithird_party/zlib $< -o $@ -ldl

bin/vpknn: src/vpknn.cpp | bin
	$(CXX) $(CXXFLAGS) -Ithird_party/zlib $< -o $@ -ldl

clean:
	rm -f bin/zmknn bin/ncdknn bin/vpknn

.PHONY: all clean
