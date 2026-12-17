set -eu
umask 077
flags="-std=c++17 -O3 -ffp-contract=off -fno-fast-math"
g++ $flags hold.cpp -o hold
sed 's/stage?95000:91000/stage?95000:115000/;s/start+64/start+128/;s/k<6;k++){/k<2;k++){/' sim.cpp >checkhmf.cpp
g++ $flags checkhmf.cpp -o checkhmf
./checkhmf 1 p >hp.csv
for m in 0 1; do ./hold $m p >hp$m.csv; done
sha256sum hp*.csv hold.cpp checkhmf.cpp >hp.sha256
chmod 400 hp.sha256 hp*.csv
./checkhmf 1 t >ht.csv &
jobs=($!)
for m in 0 1; do
 for k in mix fp; do
 (awk -F, 'NR>1{print $1,$2,$3,$5}' hp$m.csv |./hold $m $k >$k$m.csv)& jobs+=($!)
 done
done
for i in "${jobs[@]}";do wait $i;done
wc -l hp*.csv ht.csv mix*.csv fp*.csv
