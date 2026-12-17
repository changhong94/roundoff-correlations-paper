set -eu
umask 077
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off gate.cpp -o gate
for m in 0 1 2 3 4 5;do ./gate $m p >gp$m.csv;done
sha256sum gate.cpp gatebase.hpp gp*.csv >gp.sha256;chmod 400 gp*.csv gp.sha256
./gate 5 t >gt5.csv &
jobs=($!)
for m in 0 1 2 3 4; do
 (awk -F, 'NR>1{print $1,$2,$3,$6,$7,$8}' gp$m.csv | ./gate $m t >gt$m.csv)& jobs+=($!)
done
for i in "${jobs[@]}";do wait $i;done
wc -l gt*.csv
