set -eu
bash build
bash sweep 32 288 pred '2 3 512'
for f in pred-*;do test $(wc -l < "$f") = 7680;done
sha256sum plan.md starts model.hpp generate.py adaptive.cc fit.py train.py params matched.npz history.npz pred-* > locked
bash sweep 32 288 obs '-1'
