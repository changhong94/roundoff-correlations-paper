#include "gatebase.hpp"
template<int m> void dump(int seed){
 Sys<m> a(seed);
 for(auto v:{a.q,a.p}){for(auto x:v)printf("%.17g ",x);puts("");}
}
int main(){dump<0>(110000);dump<1>(115000);}
