#include "gatebase.hpp"
#include <chrono>
#include <iostream>
using Clock=chrono::steady_clock;
double elapsed(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
template<int model>struct Test{
 using S=Sys<model>;using A=typename S::A;
 static constexpr int M=S::M,D=S::dim;
 template<int mode>static S solve(S s,double h,const string&choice,double&b,double&r){
  L last=s.charge(),prior=last;A a,d,ratio,inv,f;
  for(int i=0;i<M;i++){double k=1+(choice[i]-'A')*.125;ratio[i]=k;inv[i]=1/k;d[i]=h/k;a[i]=h*k;}
  int n=lround(4.096/h);b=r=0;
  for(int j=0;j<n;j++){
   s.force(f);for(int i=0;i<M;i++){
    if constexpr(mode==0){s.p[i]+=(j?h:.5*h)*f[i];s.q[i]+=h*s.p[i];}
    else if constexpr(mode==1){s.p[i]=rnd(s.p[i]+(j?h:.5*h)*f[i]);s.q[i]=rnd(s.q[i]+h*s.p[i]);}
    else {s.p[i]=rnd(j?s.p[i]+a[i]*f[i]:ratio[i]*(s.p[i]+.5*h*f[i]));s.q[i]=rnd(s.q[i]+d[i]*s.p[i]);}
   }
   if(j%8==7){
    S t=s;if constexpr(mode==2)for(int i=0;i<M;i++)t.p[i]*=inv[i];
    L z=t.charge();b+=dot(z-last,z-last);last=z;
    if(j%64==63){r+=dot(z-prior,z-prior);prior=z;}
   }
  }
  b/=n;r/=n;return s;
 }
 static void run(bool pred){
  S(120000).check();
  puts(pred?"model,seed,h,gate,diff,spacing,phase,selected,ms_pilot,ms_choose":"model,seed,h,mode,r8,r64,dx,ms");
  for(int seed=120000;seed<120048;seed++){
   S init(seed);auto time=Clock::now();vector<pair<S,A>> v;
   if(pred){S t=init;for(int j=0;j<128;j++){S a=t.rk(.016);A f,d;a.force(f,&d);v.emplace_back(a,d);t=t.rk(.032);}}
   double pilot=elapsed(time);
   for(double h:{.000125,.00025,.0005,.001,.002}){
    printf("%d,%d,%.8g,",model,seed,h);
    if(pred){
     time=Clock::now();string st,ph,tag;int gates=0,diff=0;
     for(int i=0;i<M;i++){
      double var[8]={},loss[8]={},weight=0,near=0;
      for(auto&z:v){
       double s=0;
       if constexpr(D==1)s=1.;
       else for(int j=i-i%D;j<i-i%D+D;j++)if(i!=j)s+=z.first.q[j]*z.first.q[j];
       for(int k=0;k<8;k++){
        double b=1+k/8.,u=ulp(b*z.first.p[i])/b,x=h*h*z.second[i]/u,w=1;
        if(k==0){weight+=s*u*u;if(abs(x)<.5*(1-1/sqrt(3.)))near+=s*u*u;}
        for(int j=1;j<8;j++)w+=2*(1-j/8.)*K(j*x);
        var[k]+=s*u*u;loss[k]+=s*u*u*w;
       }
      }
      int a=min_element(var,var+8)-var,b=min_element(loss,loss+8)-loss;
      bool gate=near>=.1*weight;gates+=gate;diff+=(gate&&a!=b);
      st+=char('A'+a);ph+=char('A'+b);tag+=char('A'+(gate?b:a));
     }
     printf("%.9g,%.9g,%s,%s,%s,%.6g,%.6g\n",double(gates)/M,double(diff)/M,st.c_str(),ph.c_str(),tag.c_str(),pilot,elapsed(time));
    }else{
     double h0;int n,i;string a,c,d;
     cin>>n>>i>>h0>>a>>c>>d;assert(cin&&h==h0&&i==seed&&model==n&&d.size()==M);
     double b,r;string opts[5]={string(M,'A'),a,c,d,string(M,'I')};
     auto ref=solve<0>(init,h,opts[0],b,r);
     for(int k=0;k<5;k++){
      int mode=(seed+k)%5;
      time=Clock::now();
      auto q=mode?solve<2>(init,h,opts[mode],b,r):solve<1>(init,h,opts[0],b,r);
      double ms=elapsed(time),dx=0;for(int j=0;j<M;j++)dx+=pow(q.q[j]-ref.q[j],2);
      if(k)printf("%d,%d,%.8g,",model,seed,h);
      printf("%d,%.17g,%.17g,%.17g,%.7g\n",mode,b,r,sqrt(dx/N),ms);
     }
    }
   }
  }
 }
};
int main(int argc,char**argv){
 int m=atoi(argv[1]);bool p=argv[2][0]=='p';
 if(m==5){Sys<4>::run(p?"p":"t");return 0;}
 if(!m)Test<0>::run(p);if(m==1)Test<1>::run(p);if(m==2)Test<2>::run(p);if(m==3)Test<3>::run(p);if(m==4)Test<4>::run(p);
}
