#define main entry
#include "study.cpp"
#undef main
int main(){
auto s=init(8,81000);Vec f(8);force(s,f);step(s,f,{.001,1,2},true);
int bad=0;for(auto a:{s.q,s.p}) for(auto r:a)for(double d:{r.x,r.y}){volatile float z=d;bad+=d!=double(z);}
printf("off-grid components after first step: %d/32\n",bad);return bad!=0;
}
