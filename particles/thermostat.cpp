#define main orbitmain
#include "study.cpp"
#undef main
#include <array>
constexpr double H=.001;
constexpr int N=16,STEPS=4096;
struct Candidate{int i,j;double u,w;};
using Events=vector<vector<Candidate>>;
Events events(int seed){
 mt19937_64 g(seed+9000000);normal_distribution<double> norm;
 uniform_real_distribution<double> uni;Events all(STEPS);
 for(auto& list:all)for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
  double u=uni(g);if(u<.064)list.push_back({i,j,u,norm(g)*sqrt(2.)});
 }
 return all;
}
void soft(const State&s,Vec&f){
 for(int i=0;i<N;i++)f[i]=s.q[i]*(-1);
 for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
  V d=s.q[i]-s.q[j];double t=d.dot(d);if(t>=1)continue;assert(t>0);
  V a=d*(4*(1/sqrt(t)-1));f[i]=f[i]+a;f[j]=f[j]-a;
 }
}
struct R {double block,terminal,temp,active;int pairs;State last;};
template<bool single> R run(int seed,const Events&all,int gamma,int mode,int steps=STEPS){
 State s=init(N,seed);Vec f(N);
 auto store=[](V v){return single?v.round32():v;};
 soft(s,f);double initial=s.J(),prev=initial,t2=0,blk=0,seen=0,now=prev;
 int pairs=0;array<double,N> fraction;fraction.fill(.5);
 vector<Candidate> apply;apply.reserve(120);
 for(int m=0;m<steps;m++){
  for(int i=0;i<N;i++){
   if(fraction[i]<1)s.p[i]=store(s.p[i]+f[i]*((1-fraction[i])*H));
   s.q[i]=store(s.q[i]+s.p[i]*H);
  }
  soft(s,f);array<bool,N> touch{};apply.clear();
  for(auto z:all[m])if(z.u<gamma*H){
   V r=s.q[z.i]-s.q[z.j];if(r.dot(r)<1){
    apply.push_back(z);touch[z.i]=touch[z.j]=true;pairs++;
   }
  }
  for(int i=0;i<N;i++){
   seen+=touch[i];
   fraction[i]=touch[i]||mode==0?.5:(mode==1?1./3:1.);
   s.p[i]=store(s.p[i]+f[i]*(H*fraction[i]));
  }
  // Only touched endpoints participate. Their incoming momenta are synchronized.
  for(auto z:apply){
   int i=z.i,j=z.j;V r=s.q[i]-s.q[j];V e=r*(1/sqrt(r.dot(r)));
   V dp=e*(.5*(z.w-e.dot(s.p[i]-s.p[j])));
   s.p[i]=store(s.p[i]+dp);s.p[j]=store(s.p[j]-dp);
  }
  now=0;for(int i=0;i<N;i++){
   V p=s.p[i]+f[i]*(H*(.5-fraction[i]));
   now+=s.q[i].cross(p);t2+=p.dot(p);
  }
  if(m%64==63){blk+=(now-prev)*(now-prev);prev=now;}
 }
 for(int i=0;i<N;i++)s.p[i]=s.p[i]+f[i]*(H*(.5-fraction[i]));
 return {blk/(steps/64.),(now-initial)*(now-initial),t2/(2.*N*steps),seen/(N*steps),pairs,s};
}
int main(){
 // In a 1-D radial pair with prescribed relative speed w, the thermostat resets
 // the relative speed. Merging before it would discard the second half force.
 double h=.001,Fa=2,Fb=-2,w=1.25;
 fprintf(stderr,"radial relative speed: true %.9g, merged before %.9g, after %.9g\n",w+h*(Fa-Fb)/2,w,w+h*(Fa-Fb));
 auto e=events(82000);
 for(int gamma:{1,16,64}){
  auto v=run<false>(82000,e,gamma,0,256);
  for(int mode:{1,2}){
   auto x=run<false>(82000,e,gamma,mode,256);
   double err=0;for(int i=0;i<N;i++)for(auto d:{x.last.q[i]-v.last.q[i],x.last.p[i]-v.last.p[i]})err=max(err,sqrt(d.dot(d)));
   fprintf(stderr,"double replay gamma=%d mode=%d max discrepancy %.7g\n",gamma,mode,err);
   assert(v.pairs==x.pairs&&err<1e-10);
  }
 }
 puts("seed,gamma,mode,block,terminal,temp,active,pairs,ms");
 for(int seed=82000;seed<82128;seed++){
  auto all=events(seed);
  for(int gamma:{1,16,64})for(int order=0;order<3;order++){
   int mode=(seed+order)%3;
   auto t=chrono::steady_clock::now();auto r=run<true>(seed,all,gamma,mode);
   double elapsed=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
   printf("%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%.9g\n",seed,gamma,mode,r.block,r.terminal,r.temp,r.active,r.pairs,elapsed);
  }
 }
}
