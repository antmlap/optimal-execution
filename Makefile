CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
PYTHON ?= python3

.PHONY: all test study clean
all: build/execution

build/execution: src/main.cpp include/model.hpp include/simulation.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++20 -pthread -Iinclude $< -o $@

test: build/execution
	$(PYTHON) -m unittest discover -s tests -v

study: build/execution
	./build/execution --paths 1000000 --threads 4 --out results
	$(PYTHON) scripts/stress.py results
	MPLCONFIGDIR="$(CURDIR)/build/matplotlib" $(PYTHON) scripts/figure.py results

clean:
	rm -rf build
