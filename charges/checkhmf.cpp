#include <array>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cassert>
#include <algorithm>
#include <random>
#include <string>
#include <numeric>
using namespace std;
constexpr int N=24;
inline double rnd(double x){volatile float f=x;return f;}
double ulp(double x){double y=fabs(rnd(x));return y<0x1p-126?0x1p-149:ldexp(1.,ilogb(y)-23);}
using L=array<double,6>;
inline double dot(const L&x,const L&y){return inner_product(x.begin(),x.end(),y.begin(),0.);}
inline L operator-(L x,const L& y){for(int i=0;i<6;i++)x[i]-=y[i];return x;}
inline double K(double z){z-=floor(z);return 1-6*z*(1-z);}
struct Split{int a,b;double w()const{return a?double(a)/(a+b):.3863666550075672;}
 double cross(double z)const{return a?K((a+b)*.5+a*b*z/(a+b))/(a*b):0.;}};
const vector<Split> pairs={{1,1},{1,2},{1,3},{2,3},{3,5}},family={{1,1},{1,2},{2,3},{3,5},{4,5},{0,0}};
struct Point{double S,D,x,y;};
template<int model> struct Sys{
 static constexpr int dim=model<=1?1:model+1,M=N*dim;
 using A=array<double,M>;
 A q,p;
 Sys(int seed){
  mt19937_64 gen(seed+1000*model);normal_distribution<double> g;
  for(auto&x:q)x=rnd(model==1?uniform_real_distribution<double>(-M_PI,M_PI)(gen):.5*g(gen));
  for(auto&x:p)x=rnd(model==1?g(gen):.5*g(gen));
 }
 L charge()const{
  L z={};if constexpr(dim==1) z[0]=accumulate(p.begin(),p.end(),0.);
  else for(int i=0;i<M;i+=dim){int ix=0;for(int a=0;a<dim;a++)for(int b=0;b<a;b++)z[ix++]+=q[i+b]*p[i+a]-q[i+a]*p[i+b];}
  return z;
 }
 void force(A&f,A*j=nullptr)const{
  if constexpr(model==1){
   A c,s;double C=0,S=0,dC=0,dS=0;
   for(int i=0;i<M;i++){C+=(c[i]=cos(q[i]));S+=(s[i]=sin(q[i]));if(j){dC-=s[i]*p[i];dS+=c[i]*p[i];}}
   for(int i=0;i<M;i++){f[i]=(S*c[i]-C*s[i])/N;if(j)(*j)[i]=(dS*c[i]-dC*s[i]-(S*s[i]+C*c[i])*p[i])/N;}
   return;
  }
  f.fill(0.);if(j)j->fill(0.);
  for(int i=0;i<M;i+=dim){
   int b=(i+dim)%M;
   double s=1.,ds=0.;
   for(int k=0;k<dim;k++){double r=q[b+k]-q[i+k];if constexpr(model!=3){s+=r*r;if(j)ds+=2*r*(p[b+k]-p[i+k]);}}
   for(int k=0;k<dim;k++){
    double r=q[b+k]-q[i+k];double F=r*s;f[i+k]+=F;f[b+k]-=F;
    if(j){double J=ds*r+s*(p[b+k]-p[i+k]);(*j)[i+k]+=J;(*j)[b+k]-=J;}
   }
   if constexpr(model==3){
    s=1;ds=0;for(int k=i;k<i+dim;k++){s+=q[k]*q[k];if(j)ds+=2*q[k]*p[k];}
    for(int k=i;k<i+dim;k++){f[k]-=q[k]*s;if(j)(*j)[k]-=ds*q[k]+s*p[k];}
   }
  }
 }
 Sys rk(double h)const{
  A a,b,c,d;Sys t=*this;force(a);
  for(int i=0;i<M;i++)t.q[i]+=h*p[i]/2;t.force(b);
  for(int i=0;i<M;i++)t.q[i]+=h*h*a[i]/4;t.force(c);
  for(int i=0;i<M;i++)t.q[i]=q[i]+h*p[i]+h*h*b[i]/2;t.force(d);
  for(int i=0;i<M;i++){
   t.q[i]=q[i]+h*p[i]+h*h*(a[i]+b[i]+c[i])/6;
   t.p[i]=p[i]+h*(a[i]+2*b[i]+2*c[i]+d[i])/6;
  }return t;
 }
 void kick(const A&f,double c){for(int i=0;i<M;i++)p[i]=rnd(p[i]+f[i]*c);}
 void drift(double h){for(int i=0;i<M;i++)q[i]=rnd(q[i]+p[i]*h);}
 void step(A&f,double h,double w,bool first){
  kick(f,h*(first?.5:1-w));drift(h);force(f);kick(f,h*w);
 }
 void field(vector<Point>&v)const{
  A f,j;force(f,&j);
  for(int i=0;i<M;i++){
   double S=0,D=0;if constexpr(dim==1)S=1;
   else for(int k=i-i%dim;k<i-i%dim+dim;k++)if(k!=i){S+=q[k]*q[k];D+=p[k]*p[k];}
   double u=ulp(p[i]),r=ulp(q[i]);v.push_back({S*u*u,D*r*r,j[i]/u,f[i]/r});
  }
 }
 void check(){
  A f,j,a,b;force(f,&j);Sys t=*this;
  for(int i=0;i<M;i++)t.q[i]=q[i]+1e-6*p[i];t.force(a);
  for(int i=0;i<M;i++)t.q[i]=q[i]-1e-6*p[i];t.force(b);
  double err=0;
  for(int i=0;i<M;i++)err=max(err,fabs((a[i]-b[i])*5e5-j[i]));
  t=*this;t.p=f;L z=t.charge();assert(dot(z,z)<1e-22&&err<1e-6);
  t=*this;t.step(f,.001,1./3,true);
  for(int i=0;i<M;i++){volatile float x=t.q[i],y=t.p[i];assert(x==t.q[i]&&y==t.p[i]);}
  fprintf(stderr,"model %d, jerk max %.4g, torque %.4g\n",model,err,sqrt(dot(z,z)));
 }
 static void run(string mode){
  bool forecast=mode=="p"||mode=="sp",stage=mode[0]=='s';
  int start=stage?95000:115000;
  Sys(start).check();
  puts(stage?(forecast?"model,seed,h,index,rate":"model,seed,h,index,m4,m32,dx"):(forecast?"model,seed,h,index,phase,static,probe":"model,seed,h,index,obs"));
  for(int seed=start;seed<start+128;seed++){
   Sys init(seed),t=init;vector<Sys> pil;vector<Point> pts;
   if(forecast)for(int i=0;i<128;i++){pil.push_back(t.rk(.016));pil.back().field(pts);t=t.rk(.032);}
   for(int k=0;k<2;k++){
    double h=ldexp(stage?.0000625:.0005,k);int steps=lround(4.096/h);Sys ref=init;
    if(stage&&!forecast)for(int j=0;j<steps;j++)ref=ref.rk(h);
    int id=0;for(auto r:stage?family:pairs){
     printf("%d,%d,%.8g,%d,",model,seed,h,id++);
     double w=r.w(),num=0,den=0,base=0,bden=0,R=r.cross(0);
     Sys s=init; A f;
     if(!stage&&forecast){
      for(auto z:pts){
       double x=h*h*z.x,y=h*h*z.y;
       num+=z.S*(K(w*x)+K((1-w)*x)+R+r.cross(2*x))+z.D*K(y);
       den+=z.S*(2+2*r.cross(x))+z.D;base+=R*z.S;bden+=2*z.S+z.D;
      }
      double u=0,v=0;for(auto a:pil){
       a.force(f);a.kick(f,h*(w-.5));for(auto&x:a.q)x=rnd(x);a.force(f);
       L l=a.charge();a.step(f,h,w,false);L m=a.charge();a.step(f,h,w,false);L n=a.charge();
       L b=m-l,c=n-m;u+=2*dot(b,c);v+=dot(b,b)+dot(c,c);
      }printf("%.17g,%.17g,%.17g\n",num/den,base/bden,u/v);
     }else if(!stage){
      L prev={},last=s.charge();s.force(f);
      for(int j=0;j<steps;j++){s.step(f,h,w,j==0);L b=s.charge(),d=b-last;num+=dot(d,prev);den+=dot(d,d);last=b;prev=d;}
      printf("%.17g\n",num/den);
     }else if(forecast){
      for(auto z:pts){double x=4*h*h*z.x,y=2*h*h*z.y;
       for(int l=0;l<4;l++){
        double a=K(l*w*x)+K(l*(1-w)*x)+r.cross((l+.5)*x)+r.cross((l-.5)*x);
        double d=2*K(l*y)+K((l+1-w)*y)+K((l-1+w)*y);
        num+=(l?2*(1-l/4.):1)*(a*z.S+d*z.D);
       }
      }printf("%.17g\n",num/(128*12));
     }else{
      L u=s.charge(),v=u;double m4=0,m32=0;
      for(int j=0;j<steps;j++){
       s.force(f);s.kick(f,j?2*h*(j%2?1-w:w):h*w);s.drift(h);
       if(j%8==7){L a=s.charge(),b=a-u;m4+=dot(b,b);u=a;
        if(j%64==63){b=a-v;m32+=dot(b,b);v=a;}}
      }
      double dx=0;for(int i=0;i<M;i++)dx+=pow(s.q[i]-ref.q[i],2);
      printf("%.17g,%.17g,%.17g\n",m4*2/steps,m32*2/steps,sqrt(dx/N));
     }
    }
   }
  }
 }
};
int main(int argc,char**argv){
 assert(argc==3);
 switch(atoi(argv[1])){case 0:Sys<0>::run(argv[2]);break;case 1:Sys<1>::run(argv[2]);break;case 2:Sys<2>::run(argv[2]);break;case 3:Sys<3>::run(argv[2]);break;default:abort();}
}
