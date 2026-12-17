set -euo pipefail
umask 077
cd "$(dirname "$0")"
dest=$(mktemp -d "$PWD/replay.XXXXXX")
echo "$dest"
cp *.cpp *.hpp *.py run.sh hold.sh gate.sh "$dest/"
cd "$dest"
bash run.sh
g++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math units.cpp -o units
for m in 0 1;do ./units "$m" p 100000 >up$m.csv;done
for m in 0 1;do awk -F, 'NR>1{print $1,$2,$3,$4,$6}' up$m.csv | ./units "$m" t 100000 >ut$m.csv;done
bash hold.sh
bash gate.sh
python3 results.py transfer >transfer.log
python3 results.py stage >stage.log
python3 results.py units >unit.log
python3 checks.py >hold.log
python3 gate_score.py >scores.log
python3 nonmerge.py >nonmerge.csv
g++ -std=c++17 initial.cpp -o initial
python3 verify.py >verify.log
for f in cross.csv holdout.csv gated.csv nonmerge.csv;do cmp "$f" "../$f";done
