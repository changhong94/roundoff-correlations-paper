#include <iostream>
#define main origmain
#include "sim.cpp"
#undef main
#include <chrono>
using clocktype=chrono::steady_clock;
double ms(clocktype::time_point z){return chrono::duration<double,milli>(clocktype::now()-z).count();}
template<int m>void run(bool pred,int start){
 using S=Sys<m>;using A=typename S::A;
 if(pred)puts("model,seed,h,id,pred,scale,pilot_ms,screen_ms");else puts("model,seed,h,id,r8,r64,dx,ms");
 for(int seed=start;seed<start+64;seed++){
  S initial(seed);auto t=clocktype::now();vector<pair<A,A>> v;
  if(pred){S s=initial;for(int j=0;j<128;j++){
   auto mid=s.rk(.016);A f,a;mid.force(f,&a);v.emplace_back(mid.p,a);s=s.rk(.032);}}
  double pilot=ms(t);
  for(double h:{.000125,.0005,.002,.008}){
   int count=lround(4.096/h);A f;S ref=initial;
   int sel[N]={},base[N]={},best=0;double est[N][9]={},st[N][9]={},sum[8]={};
   auto c=clocktype::now();
   if(pred){
    for(auto&z:v)for(int i=0;i<N;i++)for(int k=0;k<=8;k++){
     double r=1+k/8.,u=ulp(z.first[i]*r)/r,x=h*h*z.second[i]/u,y=1;
     for(int l=1;l<8;l++)y+=2*(1-l/8.)*K(l*x);
     est[i][k]+=u*u*y/(12*128);st[i][k]+=u*u/(12*128);
    }
    for(int i=0;i<N;i++)for(int k=0;k<8;k++){
     if(est[i][k]<est[i][sel[i]])sel[i]=k;
     if(st[i][k]<st[i][base[i]])base[i]=k;
     sum[k]+=est[i][k];
    }
    best=min_element(sum,sum+8)-sum;
   }else for(int j=0;j<count;j++)ref=ref.rk(h);
   double screen=ms(c);
   for(int id=0;id<12;id++){
    if(pred){
     double expect=0;string choice;
     for(int i=0;i<N;i++){
      int k=id<9?id:id==9?sel[i]:id==10?base[i]:best;
      expect+=est[i][k];choice+=char('A'+k);}
     printf("%d,%d,%.7g,%d,%.17g,%s,%.6g,%.6g\n",m,seed,h,id,expect,choice.c_str(),pilot,screen);
    }else{
     string choice; int i0,j0,k0;double h0;
     cin>>i0>>j0>>h0>>k0>>choice;assert(cin&&i0==m&&j0==seed&&k0==id&&h0==h&&choice.size()==N);
     auto t0=clocktype::now();A r,a,d,ir;
     for(int i=0;i<N;i++){r[i]=1+(choice[i]-'A')/8.;a[i]=r[i]*h;d[i]=h/r[i];ir[i]=1./r[i];}
     S s=initial;double u=s.charge()[0],w=u,e=0,b=0;
     for(int j=0;j<count;j++){
      s.force(f);
      for(int i=0;i<N;i++){
       if(j==0)s.p[i]=rnd(r[i]*(s.p[i]+.5*h*f[i]));
       else s.p[i]=rnd(s.p[i]+a[i]*f[i]);
       s.q[i]=rnd(s.q[i]+d[i]*s.p[i]);
      }
      if(j%8==7){
       double now=inner_product(s.p.begin(),s.p.end(),ir.begin(),0.);
       e+=(now-u)*(now-u);u=now;
       if(j%64==63){b+=(now-w)*(now-w);w=now;}
      }
     }
     double dx=0;for(int i=0;i<N;i++)dx+=pow(s.q[i]-ref.q[i],2);
     printf("%d,%d,%.7g,%d,%.17g,%.17g,%.17g,%.8g\n",m,seed,h,id,e/count,b/count,sqrt(dx/N),ms(t0));
    }
   }
  }
 }
}
int main(int argc,char**argv){
 if(atoi(argv[1]))run<1>(argv[2][0]=='p',atoi(argv[3]));else run<0>(argv[2][0]=='p',atoi(argv[3]));
}
