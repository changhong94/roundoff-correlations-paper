set -eu
python3 make_repeat.py
clang++ -O3 -std=c++17 -ffp-contract=off repeat.cc -o repeat
for i in 0 1 2 3 4;do ./repeat $i 32 288 2 > rep$i & done
wait
wc -c rep?
