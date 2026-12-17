#define main orbit
#include "study.cpp"
#undef main
struct F{float x,y;};
struct Result{State last;double block,energyerr;};
double energy(const State&s){
 double e=0;for(int i=0;i<s.size();i++){
  e+=.5*s.p[i].dot(s.p[i]);
  for(int j=0;j<i;j++){V d=s.q[i]-s.q[j];e-=1./(s.size()*sqrt(.25+d.dot(d)));}
 }return e;
}
double rms(const State&a,const State&b){
 double e=0;for(int i=0;i<a.size();i++){V d=a.q[i]-b.q[i];e+=d.dot(d);}return sqrt(e/a.size());
}
template<class T> Result run(State s,int k,double h,int mode){
 int n=s.size(),m=lround(4.096/h);
 T h0=T(h),w=k==0?T(.5):k==1?T(1)/T(3):T(2*.1931833275037836);
 vector<T>x(n),y(n),vx(n),vy(n),ax(n),ay(n);
 for(int i=0;i<n;i++){x[i]=s.q[i].x;y[i]=s.q[i].y;vx[i]=s.p[i].x;vy[i]=s.p[i].y;}
 auto store=[&](T v){if(mode!=1)return v;volatile float q=v;return T(q);};
 auto calc=[&](){
  fill(ax.begin(),ax.end(),0);fill(ay.begin(),ay.end(),0);
  for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   T r=x[j]-x[i],t=y[j]-y[i],l=T(.25)+(r*r+t*t),u=T(1)/(n*l*sqrt(l));
   ax[i]+=r*u;ax[j]-=r*u;ay[i]+=t*u;ay[j]-=t*u;
  }
 };
 double last=s.J(),blocks=0,e0=energy(s);
 for(int j=0;j<m;j++){
  calc();T c=(j==0?w*h0:2*h0*(j%2?1-w:w));
  for(int i=0;i<n;i++){
   vx[i]=store(vx[i]+c*ax[i]);vy[i]=store(vy[i]+c*ay[i]);
   x[i]=store(x[i]+h0*vx[i]);y[i]=store(y[i]+h0*vy[i]);
  }
  if(j%64==63){double J=0;for(int i=0;i<n;i++)J+=double(x[i])*vy[i]-double(y[i])*vx[i];
   blocks+=(J-last)*(J-last);last=J;}
 }
 calc();
 for(int i=0;i<n;i++){
  s.q[i]={double(x[i]),double(y[i])};
  s.p[i]={double(vx[i])+double(w)*h*ax[i],double(vy[i])+double(w)*h*ay[i]};
 }
 return {s,blocks/(m/2),abs(energy(s)-e0)};
}
int main(){
 puts("n,seed,h,k,mode,rate,dx,energy,vs_double");
 for(int n:{8,32})for(int seed=86000;seed<86064;seed++){
  auto s=init(n,seed);
  for(double h:{.0005,.001,.002,.004,.008,.016}){
   State ref=s;int m=lround(4.096/h);for(int i=0;i<m;i++)ref=rk(ref,h);
   for(int k:{0,1,5}){
    auto d=run<double>(s,k,h,0);
    for(int mode:{0,1,2}){
     auto a=mode==0?d:mode==1?run<double>(s,k,h,1):run<float>(s,k,h,2);
     printf("%d,%d,%.5g,%d,%d,%.17g,%.17g,%.17g,%.17g\n",n,seed,h,k,mode,a.block,rms(a.last,ref),a.energyerr,rms(a.last,d.last));
    }
   }
  }
 }
}
