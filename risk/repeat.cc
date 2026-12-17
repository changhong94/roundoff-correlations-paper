#include "model.hpp"
#include <chrono>
#include <vector>
struct Term {double a=0,b=0;};
struct Node {double s,d,x,y;};
using Row=array<double,30>;
constexpr int H=32;
struct Result {Row den{},num{},est{},se{},stat{};array<int,30> r{};int visits=0;};
inline double poly(double x){x-=floor(x);return 1-6*x*(1-x);}
template<int id>Result solve(Model<id>& model,typename Model<id>::State st,int idx,int mode){
 Result out;constexpr int N=Model<id>::N,d=Model<id>::d;
 if(mode==0 && d==1){
  for(int j=0;j<30;j++){int a=aa[j%5],b=bb[j%5];out.est[j]=poly(.5*(a+b))/(2*a*b);}
  return out;
 }
 vector<array<Node,N>> tab(512);
 double S=0,D=0;
 for(int j=0;j<512;j++){
  auto mid=model.advance(st,.004);st=model.advance(st,.008);
  auto plus=mid.x,minus=mid.x;
  constexpr double eps=1./131072;
  for(int i=0;i<N;i++){plus[i]+=eps*mid.v[i];minus[i]-=eps*mid.v[i];}
  if(mode!=0){plus=model.accel(plus);minus=model.accel(minus);}
  auto f=mode==0?mid.x:model.accel(mid.x);
  for(int i=0;i<N;i++){
   double u=model.spacing(mid.v[i]),v=model.spacing(mid.x[i]);
   double s=d==1?1:0,t=0;
   for(int k=i-i%d;k<i-i%d+d;k++)if(k!=i){s+=mid.x[k]*mid.x[k];t+=mid.v[k]*mid.v[k];}
   s*=u*u;t*=v*v;S+=s;D+=t;
   tab[j][i]={s,t,(plus[i]-minus[i])/(2*eps*u),f[i]/v};
  }
 }
 double B=2*S+D;
 /*defer*/ int perm[H][16];
 mt19937 gen(350401+idx+id*10000);
 for(int k=0;k<H;k++){
  iota(perm[k],perm[k]+16,16*k);
  if(mode!=0 && mode!=512 && mode!=129)shuffle(perm[k],perm[k]+16,gen);
 }
 auto calc=[&](int j,int l){
  out.visits++;
  double a=aa[j%5],b=bb[j%5],h=ldexp(.0005,j/5);
  double c=.5*(a+b);
  Term val;
  for(auto &node:tab[l]){
   double x=h*h*node.x/(a+b);
   val.a+=node.s*(poly(a*x)+poly(b*x)+poly(c+2*a*b*x)/(a*b))+node.d*poly(h*h*node.y);
   val.b+=node.s*2*poly(c+a*b*x)/(a*b);
  }
  return val;
 };
 vector<array<Term,512>> tab2(30);
 Row denom{}, F{};
 for(int j=0;j<30;j++){
  int a=aa[j%5],b=bb[j%5]; denom[j]=B;F[j]=S*poly(.5*(a+b))/(a*b);
  for(int l=0;l<512;l++){auto q=calc(j,l);tab2[j][l]=q;denom[j]+=q.b;F[j]+=q.a;}
  F[j]/=denom[j];
 }
 for(int rep=0;rep<32;rep++){
  if(rep)for(int k=0;k<H;k++){
   iota(perm[k],perm[k]+16,16*k);shuffle(perm[k],perm[k]+16,gen);
  }
  for(int mode:{2,3}){
  out=Result{};
  auto cell=[&](int j,int l){out.visits++;return tab2[j][l];};
  Row va{},vb{},pen{},sa{},sb{};
 for(int j=0;j<30;j++){
  int a=aa[j%5],b=bb[j%5];double s=S/B*poly(.5*(a+b))/(a*b);
  out.stat[j]=s;
  if(mode==0){out.est[j]=s;continue;}
  if(mode>=100 && mode!=512 && mode!=129 && mode!=128){
   int count=mode-100; double scale=16./count;
   for(int k=0;k<H;k++)for(int i=0;i<count;i++){auto z=cell(j,perm[k][i]);sa[j]+=z.a;sb[j]+=z.b;}
   out.est[j]=(s*B+scale*sa[j])/max(.5*B,B+scale*sb[j]);continue;
  }
  if(mode==512||mode==128||mode==129){
   for(int k=0;k<H;k++)for(int i=0;i<(mode==512?16:4);i++){
    int node=mode==129?16*k+4*i+2:perm[k][i];
    auto z=cell(j,node);sa[j]+=z.a;sb[j]+=z.b;}
   double w=mode==512?1:4;
   out.est[j]=(s*B+w*sa[j])/max(.5*B,B+w*sb[j]);continue;
  }
  for(int k=0;k<H;k++){
   auto l=cell(j,perm[k][0]),r=cell(j,perm[k][1]);
   sa[j]+=l.a+r.a;sb[j]+=l.b+r.b;
   double da=l.a-r.a,db=l.b-r.b;
   va[j]+=.5*da*da;vb[j]+=.5*db*db;
   pen[j]+=.5*(da-s*db)*(da-s*db);
  }
  out.r[j]=1;
 }
 if(mode>=100||mode==0)return out;
 Row gain{},score{};
 int order[30];iota(order,order+30,0);
 for(int j=0;j<30;j++){
  double diff=sa[j]-out.stat[j]*sb[j];
  score[j]=diff*diff/(.5*pen[j]+1.e-200);
  gain[j]=va[j]+vb[j];
  out.r[j]=0;
 }
 stable_sort(order,order+30,[&](int a,int b){return score[a]>score[b];});
 int num=0;
 for(int j:order)if(mode==3||num<5||score[j]>4){out.r[j]=2;num++;}
 for(int k=2*num;k<60;k++){
  int best=-1;double opt=-1;
  for(int j=0;j<30;j++){
   int n=out.r[j];if(!n||n==14)continue;
   double v=gain[j]/(n*(n+1));
   if(v>opt){opt=v;best=j;}
  }
  assert(best>=0);out.r[best]++;
 }
 for(int j=0;j<30;j++){
  int r=out.r[j];if(!r){out.est[j]=out.stat[j];continue;}double a=0,b=0;
  for(int k=0;k<H;k++)for(int l=2;l<2+r;l++){
   auto z=cell(j,perm[k][l]);a+=z.a;b+=z.b;}
  if(mode==3){
   // Equal-weight mean of the four sampled nodes, with a screen-based gate.
   out.den[j]=B+4*(sb[j]+b);out.num[j]=out.stat[j]*B+4*(sa[j]+a);double den=max(.5*B,out.den[j]);
   out.est[j]=(out.stat[j]*B+4*(sa[j]+a))/den;
   out.se[j]=16*sqrt((1./4-1./16)*pen[j])/den;
   continue;
  }
  double den=B+sb[j]+14.*b/r;
  out.den[j]=den;out.num[j]=out.stat[j]*B+sa[j]+14.*a/r;den=max(den,.5*B);
  out.est[j]=(out.stat[j]*B+sa[j]+14.*a/r)/den;
  out.se[j]=14*sqrt((1./r-1./14)*pen[j])/den;
 }
 assert(out.visits==3840);
 for(int j=0;j<30;j++){
  double f=F[j],s=out.stat[j],raw=out.est[j],end=abs(raw-s)>3*out.se[j]?raw:s;
  double stop=!out.r[j]?s-f:0;
  double exactD=out.r[j]?out.num[j]/denom[j]-f:0;
  double linear=out.r[j]?(out.num[j]-f*out.den[j])/denom[j]:0;
  double vals[]={f,end,stop,linear,raw-f-stop-linear,end-raw,exactD,double(out.r[j]&&out.den[j]<.5*B)};
  cout.write((char*)vals,sizeof(vals));
 }
 }
 }return out;
}
template<int id>void batch(int start,int end,int mode){
 Model<id> m;
 for(int i=start;i<end;i++){
  auto s=m.init(i);
  if(mode==-1){for(int j=0;j<30;j++)m.simulate(s,j);continue;}
  auto z=solve<id>(m,s,i,mode);
  for(int j=0;j<0;j++)cout<<z.est[j]<<' '<<z.stat[j]<<' '<<z.se[j]<<' '<<z.r[j]<<'\n';
 }
}
int main(int argc,char**v){
 cout<<setprecision(17);int i=atoi(v[1]),a=atoi(v[2]),b=atoi(v[3]),m=atoi(v[4]);
 switch(i){case 0:batch<0>(a,b,m);break;case 1:batch<1>(a,b,m);break;case 2:batch<2>(a,b,m);break;case 3:batch<3>(a,b,m);break;case 4:batch<4>(a,b,m);}return 0;
}
