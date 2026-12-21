#!/usr/bin/env bash
# Build DREAMPlace (CPU, or CUDA if nvcc is present) against the installed PyTorch.
# Needs: cmake, g++, bison, flex, boost, tcl, cairo (Ubuntu:
#   sudo apt-get install -y cmake bison flex libboost-all-dev tcl libcairo2-dev)
# and the Python packages: pip install pyunpack patool cairocffi pkgconfig shapely \
#   torch_optimizer==0.3.0 ncg_optimizer==0.2.2
#
# Usage: scripts/build_dreamplace.sh [DIR]   (default ~/DREAMPlace; installs to DIR/install)
#
# Patches applied for current toolchains (PyTorch >= 2.6, NumPy 2):
#   * C++20 (PyTorch headers require it)
#   * _GLIBCXX_USE_CXX11_ABI taken from torch (DREAMPlace hard-codes 0)
#   * lemon's array_map.h: allocator.construct/destroy -> std::allocator_traits (removed in C++20)
#   * np.string_ -> np.bytes_ (removed in NumPy 2)
set -euo pipefail
DIR=${1:-$HOME/DREAMPlace}
COMMIT=${DREAMPLACE_COMMIT:-4adf954dfce83712c4cbee541b5208ca315fda11}   # tested commit
if [ ! -d "$DIR/.git" ]; then
  git clone --recursive https://github.com/limbo018/DREAMPlace.git "$DIR"
fi
cd "$DIR"
if [ -n "$COMMIT" ]; then git checkout -q "$COMMIT" && git submodule update --init --recursive; fi
sed -i 's/set(CMAKE_CXX_STANDARD 17)/set(CMAKE_CXX_STANDARD 20)/' CMakeLists.txt
AM=thirdparty/Limbo/limbo/thirdparty/lemon/lemon/bits/array_map.h
sed -i -E 's/allocator\.construct\(/std::allocator_traits<Allocator>::construct(allocator, /g; s/allocator\.destroy\(/std::allocator_traits<Allocator>::destroy(allocator, /g' "$AM"
grep -q "#include <memory>" "$AM" || sed -i '0,/#include/s//#include <memory>\n#include/' "$AM"
grep -rl "np\.string_" --include=*.py dreamplace | xargs -r sed -i 's/np\.string_/np.bytes_/g'
ABI=$(python -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
mkdir -p build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX="$DIR/install" -DPython_EXECUTABLE="$(which python)" -DCMAKE_CXX_ABI="$ABI"
make -j"$(nproc)" install
echo "DREAMPlace installed in $DIR/install"
