#include "model.hpp"
#include <chrono>
volatile double sink;
template<int m>double measure(Model<m>&model,typename Model<m>::State state){
 using A=typename Model<m>::Q;
 auto obs=[](const typename Model<m>::State&s){
  constexpr int d=Model<m>::d;
  A q{};
  for(int i=0;i<Model<m>::n;i++){
   if constexpr(d==1)q[0]+=s.v[i];
   else{int k=0;for(int a=1;a<d;a++)for(int b=0;b<a;b++){
    int x=i*d+b,y=i*d+a;
    q[m==4?i:k++]+=s.x[x]*s.v[y]-s.x[y]*s.v[x];
   }}
  }return q;
 };
 double sum=0;
 for(int j=0;j<30;j++){
  auto s=state;
  A prev=obs(s),diff{};
  auto f=model.accel(s.x);
  int steps=8192>>(j/5);double h=4.096/steps,c=double(aa[j%5])/(aa[j%5]+bb[j%5]),lag=0,den=0;
  for(int l=0;l<steps;l++){
   for(int i=0;i<Model<m>::N;i++){
    s.v[i]=float(s.v[i]+(l?h*(1-c):h/2)*f[i]);
    s.x[i]=float(s.x[i]+h*s.v[i]);
   }
   f=model.accel(s.x);
   for(int i=0;i<Model<m>::N;i++)s.v[i]=float(s.v[i]+(c*h)*f[i]);
   A z=obs(s);
   for(int i=0;i<Model<m>::L;i++){double dz=z[i]-prev[i];den+=dz*dz;lag+=diff[i]*dz;diff[i]=dz;}
   prev=z;
  }
  sum+=lag/den;
 }
 return sum;
}
template<int m>void run(){
 Model<m> model;
 for(int k=-1;k<5;k++)for(int i=32;i<40;i++){
  auto s=model.init(i);
  auto a=chrono::steady_clock::now();
  double val=measure<m>(model,s);sink=val;
  auto b=chrono::steady_clock::now();
  if(k>=0)cout<<m<<' '<<k<<' '<<i<<' '<<chrono::duration<double,milli>(b-a).count()<<' '<<val<<endl;
 }
}
int main(){cout<<setprecision(17);run<0>();run<1>();run<2>();run<3>();run<4>();}
