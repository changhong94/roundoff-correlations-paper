#include <array>
#include <cmath>
#include <random>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cassert>
using namespace std;
constexpr int aa[]={1,2,3,1,4},bb[]={4,5,4,7,7};
template<int id>struct Model{
 static constexpr int d=id==4?2:id<2?1:id+1,n=id==4?16:24,N=n*d,L=id==4?n:d==1?1:d*(d-1)/2;
 using V=array<double,N>;using Q=array<double,L>;
 struct State{V x,v;};
 State init(int i){
  State s;
  if constexpr(id==4){
   ifstream in("starts",ios::binary); in.seekg(i*N*2*4);float t;
   for(auto a:{&s.x,&s.v})for(auto &v:*a){in.read((char*)&t,4);v=t;}assert(in.good());
  }else{
   mt19937_64 gen((i<32?850000+i:10850000+i-32)+id*1000);
   normal_distribution<> g;uniform_real_distribution<> u(-M_PI,M_PI);
   for(double &x:s.x)x=float(id==1?u(gen):g(gen)/2);
   for(double &v:s.v)v=float(g(gen)*(id==1?1:.5));
  }return s;
 }
 V accel(const V& x){
  V a{};
  for(int i=0;i<N;i+=d){
   if constexpr(id==1){
    for(int j=0;j<i;j++){double t=sin(x[i]-x[j])/n;a[j]+=t;a[i]-=t;}
   }else if constexpr(id==4){
    double r=.25+x[i]*x[i]+x[i+1]*x[i+1],z=-1/(r*sqrt(r));a[i]=x[i]*z;a[i+1]=x[i+1]*z;
   }else{
    int j=(i+d)%N;double z=1;
    for(int l=0;l<d;l++){double b=id==3?x[i+l]:x[j+l]-x[i+l];z+=b*b;}
    for(int l=0;l<d;l++){double b=(x[j+l]-x[i+l])*(id==3?1:z);a[i+l]+=b;a[j+l]-=b;if(id==3)a[i+l]-=z*x[i+l];}
   }
  }return a;
 }
 State add(State s,const State& b,double w){for(int j=0;j<N;j++){s.x[j]+=w*b.x[j];s.v[j]+=w*b.v[j];}return s;}
 State rhs(State s){return {s.v,accel(s.x)};}
 State advance(State s,double h){
  State k1=rhs(s),k2=rhs(add(s,k1,h/2)),k3=rhs(add(s,k2,h/2)),k4=rhs(add(s,k3,h));
  return add(add(add(add(s,k1,h/6),k2,h/3),k3,h/3),k4,h/6);
 }
 double spacing(double x){float t=fabs(float(x));return double(nextafterf(t,INFINITY))-t;}
 void observe(State s,Q &hi,Q &low,Q &tree){
  hi={};low={};tree={};
  float terms[L][32]={};
  for(int i=0;i<n;i++){
   auto save=[&](int k,double a,float b){hi[k]+=a;low[k]=float(float(low[k])+b);terms[k][i]=b;};
   if constexpr(d==1)save(0,s.v[i],float(s.v[i]));
   else{
    int k=0;
    for(int j=1;j<d;j++)for(int l=0;l<j;l++){
     int a=i*d+l,b=i*d+j;
     double x=s.x[a]*s.v[b],y=s.x[b]*s.v[a];
     save(id==4?i:k++,x-y,float(x)-float(y));
    }
   }
  }
  for(int k=0;k<L;k++){for(int j=1;j<32;j*=2)for(int i=0;i<32;i+=2*j)terms[k][i]+=terms[k][i+j];tree[k]=terms[k][0];}
 }
 void simulate(State s,int m){
  int steps=8192>>(m/5);double h=4.096/steps,c=double(aa[m%5])/(aa[m%5]+bb[m%5]);
  Q z[3],prev[3],diff[3]={};double lag[3]={},pw[3]={};observe(s,prev[0],prev[1],prev[2]);
  V f=accel(s.x);
  for(int j=0;j<steps;j++){
   for(int i=0;i<N;i++){
    s.v[i]=float(s.v[i]+(j?h*(1-c):h/2)*f[i]);
    s.x[i]=float(s.x[i]+h*s.v[i]);
   }
   f=accel(s.x);
   for(int i=0;i<N;i++)s.v[i]=float(s.v[i]+(c*h)*f[i]);
   observe(s,z[0],z[1],z[2]);
   for(int k=0;k<3;k++)for(int i=0;i<L;i++){
    double inc=z[k][i]-prev[k][i];lag[k]+=inc*diff[k][i];pw[k]+=inc*inc;prev[k][i]=z[k][i];diff[k][i]=inc;
   }
  }
  for(int k=0;k<3;k++){assert(pw[k]>0);cout<<lag[k]/pw[k]<<' ';}cout<<'\n';
 }
};
