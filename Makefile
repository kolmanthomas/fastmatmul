CC=g++-15

CXXFLAGS = -std=gnu++17 -g
CXXFLAGS_FAST = -std=gnu++17 -O3 -march=native -mtune=native

# If you want integer matmul instead of float matmul
FLAGS=-DUSE_TYPE_INT


all:
	$(CC) $(CXXFLAGS) -o fmm fastmatrixmul.cpp 

fast:
	$(CC) $(CXXFLAGS_FAST) -o fmm fastmatrixmul.cpp
