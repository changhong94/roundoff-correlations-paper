set -eu
umask 077
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off sim.cpp -o sim
for task in p sp t st; do
 jobs=()
 for n in 0 1 2 3; do ./sim $n $task >"$task$n.csv" 2>"$task$n.log" & jobs+=($!); done
 for i in "${jobs[@]}"; do wait $i; done
 sha256sum sim.cpp "$task"[0-3].csv >"$task".sha256
 chmod 400 "$task"[0-3].csv "$task".sha256
 wc -l "$task"[0-3].csv
done
