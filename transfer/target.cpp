#include "systems.hpp"
template<typename T,int m>array<T,6> readq(const Sys<m>&s){
 constexpr int d=Sys<m>::dim;
 array<T,6> z{};
 if constexpr(d==1){for(auto p:s.p)z[0]+=T(p);}
 else for(int i=0;i<N*d;i+=d){int j=0;for(int a=0;a<d;a++)for(int b=0;b<a;b++)
 z[j++]+=T(s.q[i+b])*T(s.p[i+a])-T(s.q[i+a])*T(s.p[i+b]);}
 return z;
}
template<int m>void run(int start,int stop){
 using S=Sys<m>;constexpr int d=S::dim,dim=d==1?1:d*(d-1)/2;
 for(int i=start;i<stop;i++)for(int k=0;k<6;k++)for(auto r:pairs){
  S s(850000+i);typename S::A f;s.force(f);
  double h=ldexp(.0005,k);
  long double old[4][6]={},lag[4]={},power[4]={},diff[4]={},mix[4]={},pert[4]={};
  array<long double,6> last{};L prev{},st{};array<float,6> low{};
  for(int j=0;j<=lround(4.096/h);j++){
   if(j)s.step(f,h,r.w(),j==1);
   auto v=s.charge();auto l=readq<float>(s);auto ref=readq<long double>(s);
   for(int a=0;a<dim;a++){
    double sv=rnd(v[a]);
    if(j){
     long double z[]={ref[a]-last[a],v[a]-prev[a],sv-st[a],double(l[a])-low[a]};
     for(int b=0;b<4;b++){
      lag[b]+=z[b]*old[b][a];power[b]+=z[b]*z[b];
      diff[b]+=(z[b]-z[0])*(z[b]-z[0]);
      mix[b]+=z[1]*(old[b][a]-old[1][a])+(z[b]-z[1])*old[1][a];
      pert[b]+=(z[b]-z[1])*(old[b][a]-old[1][a]);
     }
     for(int b=0;b<4;b++)old[b][a]=z[b];
    }
    st[a]=sv;
   }
   last=ref;prev=v;low=l;
  }
  printf("%d,%d,%d,%d,%d",m,i,k,r.a,r.b);
  assert(power[0]>0&&power[1]>0);
  for(int j=0;j<4;j++){
   if(power[j]>0)assert(fabsl((lag[1]+mix[j]+pert[j]-lag[j])/power[j])<1e-11);
   printf(",%.17Lg,%.17Lg,%.17Lg,%.17Lg,%.17Lg",lag[j]/power[j],2*sqrtl(diff[j]/power[0]),lag[1]/power[j],mix[j]/power[j],pert[j]/power[j]);
  }puts("");
 }
}
int main(int argc,char**argv){
 int m=atoi(argv[1]),a=atoi(argv[2]),b=atoi(argv[3]);
 if(!m)run<0>(a,b);if(m==1)run<1>(a,b);if(m==2)run<2>(a,b);if(m==3)run<3>(a,b);
}
