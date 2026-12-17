set -eu
for folder in . follow;do
 (
 cd "$folder"
 python3 generate.py
 bash build
 bash sweep 32 192 check '2 3 128 -1'
 for i in 0 1 2 3 4;do
  for m in 2 3 128;do cmp check-$m-$i pred-$m-$i;done
  cmp check--1-$i obs--1-$i
 done
 sha256sum -c frozen | tail -1
 echo "$folder verified"
 )
done
