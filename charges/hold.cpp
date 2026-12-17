#include <iostream>
#define main origmain
#include "sim.cpp"
#undef main
const double hs[2][4]={{.000125,.0001,.00015,.002},{.0005,.0004,.0006,.002}};
template<int m,class T>struct Stepper{
 using A=array<T,N>;
 A q,p,f,ratio,drift,kick;
 Stepper(const Sys<m>&s,string choice,double h){
  for(int i=0;i<N;i++){q[i]=s.q[i];p[i]=s.p[i];ratio[i]=1+(choice[i]-'A')*.125;drift[i]=h/ratio[i];kick[i]=h*ratio[i];}
 }
 void calc(){
  if constexpr(m==1){
   A c,s;T C=0,S=0;for(int i=0;i<N;i++){C+=(c[i]=cos(q[i]));S+=(s[i]=sin(q[i]));}
   for(int i=0;i<N;i++)f[i]=(S*c[i]-C*s[i])/N;
  }else{
   f.fill(0);for(int i=0;i<N;i++){
    int j=(i+1)%N;T r=q[j]-q[i],v=r*(1+r*r);f[i]+=v;f[j]-=v;}
  }
 }
 template<bool rounded> void solve(double h,int count,double &b8,double &b64){
  auto store=[](T val){if constexpr(rounded && sizeof(T)==8)return T(rnd(val));else return val;};
  double last=accumulate(p.begin(),p.end(),0.),u=last;
  b8=b64=0;
  for(int j=0;j<count;j++){
   calc();
   for(int i=0;i<N;i++){
    p[i]=store(j?p[i]+kick[i]*f[i]:ratio[i]*(p[i]+T(.5)*T(h)*f[i]));
    q[i]=store(q[i]+drift[i]*p[i]);
   }
   if(j%8==7){
    double z=0;for(int i=0;i<N;i++)z+=double(p[i])/ratio[i];
    b8+=(z-last)*(z-last);last=z;
    if(j%64==63){b64+=(z-u)*(z-u);u=z;}
   }
  }b8/=count;b64/=count;
 }
};
template<int m>void go(string mode){
 bool forecast=mode=="p";bool fp=mode=="fp";
 using S=Sys<m>;using A=typename S::A;
 puts(forecast?"seed,h,id,pred,scale":"seed,h,id,r8,r64,dx,dround");
 for(int seed=110000;seed<110128;seed++){
  S init(seed),pilot=init;vector<pair<A,A>> nodes;
  if(forecast)for(int j=0;j<128;j++){S a=pilot.rk(.016);A f,d;a.force(f,&d);nodes.emplace_back(a.p,d);pilot=pilot.rk(.032);}
  for(double h:hs[m]){
   int count=64*lround(4.096/h/64);
   double E[N][8]={},V[N][8]={},sum[8]={},b,c;int best[N]={},simple[N]={};
   Stepper<m,double> exact(init,string(N,'A'),h);S ref=init;
   if(forecast){
    for(auto& z:nodes)for(int i=0;i<N;i++)for(int k=0;k<8;k++){
     double r=1+.125*k,u=ulp(z.first[i]*r)/r,d=h*h*z.second[i]/u,w=1;
     for(int l=1;l<8;l++)w+=2*(1-l/8.)*K(l*d);
     E[i][k]+=u*u*w/(12*128);V[i][k]+=u*u/(12*128);
    }
    for(int i=0;i<N;i++)for(int k=0;k<8;k++){
     if(E[i][k]<E[i][best[i]])best[i]=k;
     if(V[i][k]<V[i][simple[i]])simple[i]=k;sum[k]+=E[i][k];
    }
   }else{
    for(int j=0;j<count;j++)ref=ref.rk(h);
    exact.template solve<false>(h,count,b,c);
   }
   for(int id:{0,8,9,10,11}){
    printf("%d,%.8g,%d,",seed,h,id);
    if(forecast){
     string code;double a=0;
     for(int i=0;i<N;i++){
      int k=id==9?best[i]:id==10?simple[i]:id==11?int(min_element(sum,sum+8)-sum):id;
      code+=char('A'+k);a+=E[i][k%8];
     }printf("%.17g,%s\n",a,code.c_str());
    }else{
     int n,t;double hh;string code;cin>>n>>hh>>t>>code;assert(cin&&n==seed&&hh==h&&t==id&&code.size()==N);
     auto compute=[&](auto type){
      Stepper<m,decltype(type)> op(init,code,h);
      op.template solve<true>(h,count,b,c);
      double e=0,r=0;
      for(int i=0;i<N;i++){e+=pow(op.q[i]-ref.q[i],2);r+=pow(op.q[i]-exact.q[i],2);}
      printf("%.17g,%.17g,%.17g,%.17g\n",b,c,sqrt(e/N),sqrt(r/N));
     };
     if(fp)compute(0.f);else compute(0.);
    }
   }
  }
 }
}
int main(int argc,char**argv){if(atoi(argv[1]))go<1>(argv[2]);else go<0>(argv[2]);}
