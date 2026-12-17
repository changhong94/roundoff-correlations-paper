set -eu
sha256sum -c locked
g++ -O3 -std=c++17 -ffp-contract=off target.cpp -o target
batch(){
 for m in 0 1 2 3; do ./target $m $1 $2 > $3$m.csv & done
 wait
 cat $3[0123].csv > $3.csv
}
batch 0 64 cal
python3 calibrate.py
batch 64 160 test
