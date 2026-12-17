set -eu
bash build
bash sweep 32 192 pred '1 2 3 128 129 512 103 105 106'
for f in pred-*;do test $(wc -l < "$f") = 4800;done
sha256sum plan.md model.hpp starts generate.py adaptive.cc pred-* > frozen
bash sweep 32 192 obs '-1'
