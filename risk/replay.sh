set -eu
for d in . transfer;do
 (
 cd "$d"
 sha256sum -c locked > /dev/null
 python3 generate.py
 bash build
 if [ "$d" = "." ];then n=288;else n=192;fi
 bash sweep 32 $n replay '3 2 512 -1'
 for i in 0 1 2 3 4; do
  for j in 2 3 512;do cmp replay-$j-$i pred-$j-$i;done
  cmp replay--1-$i obs--1-$i
 done
 echo "matched $d"
 )
done
