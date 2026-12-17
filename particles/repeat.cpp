#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <cassert>
using namespace std;
struct V {
 double x=0,y=0;
 V operator+(V b)const{return {x+b.x,y+b.y};}
 V operator-(V b)const{return {x-b.x,y-b.y};}
 V operator*(double c)const{return {x*c,y*c};}
 double dot(V b)const{return x*b.x+y*b.y;}
 double cross(V b)const{return x*b.y-y*b.x;}
 V round32()const{volatile float u=x,v=y;return {double(u),double(v)};}
};
using Vec=vector<V>;
struct State{
 Vec q,p;
 State(int n):q(n),p(n){}
 int size()const{return q.size();}
 double J()const{double v=0; for(int i=0;i<size();++i)v+=q[i].cross(p[i]);return v;}
};
State init(int n,int seed){
 mt19937_64 rng(seed);normal_distribution<double> d;
 State s(n);for(auto a:{&s.q,&s.p})for(auto &v:*a)v=V{d(rng),d(rng)}.round32();
 return s;
}
void force(const State&s,Vec&f,Vec*jerk=nullptr){
 int n=s.size();fill(f.begin(),f.end(),V{});if(jerk)fill(jerk->begin(),jerk->end(),V{});
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
  V r=s.q[j]-s.q[i];double t=.25+r.dot(r),w=1./(n*t*sqrt(t));V a=r*w;
  f[i]=f[i]+a; f[j]=f[j]-a;
  if(jerk){V v=s.p[j]-s.p[i],d=(v-r*(3*r.dot(v)/t))*w;
   (*jerk)[i]=(*jerk)[i]+d;(*jerk)[j]=(*jerk)[j]-d;}
 }
}
State rk(const State&s,double h){
 int n=s.size();State y=s;Vec a(n),b(n),c(n),d(n);
 force(s,a);
 for(int i=0;i<n;i++)y.q[i]=s.q[i]+s.p[i]*(h/2);
 force(y,b);
 for(int i=0;i<n;i++)y.q[i]=y.q[i]+a[i]*(h*h/4);
 force(y,c);
 for(int i=0;i<n;i++)y.q[i]=s.q[i]+s.p[i]*h+b[i]*(h*h/2);
 force(y,d);
 for(int i=0;i<n;i++){
  y.q[i]=s.q[i]+s.p[i]*h+(a[i]+b[i]+c[i])*(h*h/6);
  y.p[i]=s.p[i]+(a[i]+(b[i]+c[i])*2+d[i])*(h/6);
 }
 return y;
}
using Orbit=vector<State>;
Orbit pilot(State s){
 Orbit v;v.reserve(128);
 for(int i=0;i<128;i++){v.push_back(rk(s,.016));s=rk(s,.032);}
 return v;
}
struct Cell{double h;int a,b;};
vector<Cell> grid(){
 vector<Cell> v;
 for(double h:{.0005,.001,.002,.004,.008,.016})for(auto a:vector<pair<int,int>>{{1,1},{1,2},{1,3},{2,3},{3,5}})v.push_back({h,a.first,a.second});
 return v;
}
inline double K(int m,int n,double x){
 int g=gcd(m,n);double z=(m+n)*.5/g+(m*n/g)*x;
 z-=floor(z);return (1-6*z*(1-z))*g*g/(m*n);
}
inline double ulp(double x){volatile float q=x;return ldexp(1.,max(-126,ilogb(abs(double(q))))-23);}
struct Point{double S,D,X,Y;};
vector<Point> field(const Orbit&v){
 int n=v.front().size();Vec f(n),j(n);vector<Point> arr;arr.reserve(2*n*v.size());
 for(auto&s:v){force(s,f,&j);for(int i=0;i<n;i++)for(int axis:{0,1}){
  auto a=[axis](V w){return axis?w.y:w.x;};auto b=[axis](V w){return axis?w.x:w.y;};
  double u=ulp(a(s.p[i])),v=ulp(a(s.q[i])),k=u*b(s.q[i]),d=v*b(s.p[i]);
  arr.push_back({k*k,d*d,a(j[i])/u,a(f[i])/v});
 }}
 return arr;
}
struct Forecast {double phase,base,rate;};
Forecast predict(const vector<Point>&v,Cell g){
 auto [h,a,b]=g;double num=0,den=0,S=0,D=0,R=K(a,b,0);
 for(auto z:v){double x=h*h*z.X/(a+b),y=h*h*z.Y;
  num+=z.S*(K(a,a,x)+K(b,b,x)+R+K(b,a,2*x))+z.D*K(1,1,y);
  den+=z.S*(2+2*K(b,a,x))+z.D;S+=z.S;D+=z.D;
 }
 return {num/den,R*S/(2*S+D), (den+2*(63./64)*num)/(12*128)};
}
double step(State&s,Vec&f,Cell g,bool first){
 auto [h,a,b]=g;double left=first?.5:double(b)/(a+b),right=double(a)/(a+b);
 for(int i=0;i<s.size();i++){s.p[i]=(s.p[i]+f[i]*(left*h)).round32();s.q[i]=(s.q[i]+s.p[i]*h).round32();}
 force(s,f);
 for(int i=0;i<s.size();i++)s.p[i]=(s.p[i]+f[i]*(right*h)).round32();
 return s.J(); // exact total torque vanishes, no readout needed
}
struct Outcome{double lag,block;};
Outcome target(State s,Cell g){
 Vec f(s.size());force(s,f);double last=s.J(),start=last,prior=0,num=0,den=0,blocks=0;
 int m=lround(4.096/g.h);
 for(int i=0;i<m;i++){
  double j=step(s,f,g,i==0),z=j-last;last=j;num+=prior*z;den+=z*z;prior=z;
  if(i%64==63){blocks+=(j-start)*(j-start);start=j;}
 }
 return {num/den,blocks/m};
}
double probe(const Orbit&v,Cell g){
 double num=0,den=0;Vec f(v.front().size());
 for(auto s:v){force(s,f);
  for(int i=0;i<s.size();i++){s.q[i]=s.q[i].round32();s.p[i]=(s.p[i]+f[i]*(g.h*(double(g.a)/(g.a+g.b)-.5))).round32();}
  force(s,f);double start=s.J(),mid=step(s,f,g,false),end=step(s,f,g,false);
  double x=mid-start,y=end-mid;num+=2*x*y;den+=x*x+y*y;
 }
 return num/den;
}
volatile double sink=0;
template<class Op> double ms(Op fn){
 auto t=chrono::steady_clock::now();double v=fn();sink+=v;
 return chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
}
void bench(){
 puts("n,rep,grid,h,k,phase_ms,probe_ms,target_ms");
 for(int n:{8,32,64}){auto s=init(n,84000);
  for(int r=-1;r<7;r++) for(int g=0;g<13;g++){
   vector<Cell> cells=grid();double h=-1;
   if(g<12){h=cells[5*(g%6)].h;if(g<6)cells={cells[5*g+1]};else cells=vector<Cell>(cells.begin()+(g-6)*5,cells.begin()+(g-5)*5);}
   double t[3]={};
   for(int l=0;l<3;l++){
    int o=(l+r+3)%3;
    if(o==0)t[o]=ms([&](){auto a=field(pilot(s)); double z=0;for(auto c:cells){auto x=predict(a,c);z+=x.phase+x.rate+x.base;}return z;});
    if(o==1)t[o]=ms([&](){auto a=pilot(s);double z=0;for(auto c:cells)z+=probe(a,c);return z;});
    if(o==2)t[o]=ms([&](){double z=0;for(auto c:cells){auto x=target(s,c);z+=x.lag+x.block;}return z;});
   }
   if(r>=0)printf("%d,%d,%d,%.4f,%zu,%.7g,%.7g,%.7g\n",n,r,g,h,cells.size(),t[0],t[1],t[2]);
  }
 }
}
int main(int argc,char**argv){
 string mode=argv[1];if(mode=="bench"){bench();return 0;}
 if(mode=="check"){
  auto s=init(32,84000);Vec f(32),j(32),b(32),c(32);force(s,f,&j);auto l=s,r=s;
  double a=0,e=0;for(int i=0;i<32;i++){l.q[i]=s.q[i]-s.p[i]*1e-5;r.q[i]=s.q[i]+s.p[i]*1e-5;a+=s.q[i].cross(f[i]);}
  force(l,b);force(r,c);for(int i=0;i<32;i++){V d=(c[i]-b[i])*5e4-j[i];e=max(e,sqrt(d.dot(d)));}
  printf("torque %.8g jerk %.8g\n",a,e);assert(abs(a)<1e-12&&e<1e-7);
  assert(K(1,2,0)==-.25);assert(ulp(1.5)==ldexp(1.,-23));return 0;
 }
 bool pred=mode=="forecast";assert(pred||mode=="target");
 puts(pred?"n,seed,h,a,b,phase,base,rate,probe":"n,seed,h,a,b,lag,block");
 for(int n:{8,32})for(int seed=84000;seed<84064;seed++){
  auto s=init(n,seed);Orbit o;vector<Point> a;if(pred){o=pilot(s);a=field(o);}
  for(auto g:grid()){
   printf("%d,%d,%.4f,%d,%d,",n,seed,g.h,g.a,g.b);
   if(pred){auto p=predict(a,g);printf("%.17g,%.17g,%.17g,%.17g\n",p.phase,p.base,p.rate,probe(o,g));}
   else{auto t=target(s,g);printf("%.17g,%.17g\n",t.lag,t.block);}
  }
 }
 return 0;
}
