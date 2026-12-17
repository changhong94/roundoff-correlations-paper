#define main oldmain
#include "study.cpp"
#undef main
struct Native{
 float x[64],y[64],p[64],v[64],ax[64],ay[64];
 explicit Native(const State&s,Cell g,bool interior){
  assert(s.size()==64);
  Vec acc(64);if(interior)force(s,acc);
  for(int i=0;i<64;i++){
   x[i]=s.q[i].x;y[i]=s.q[i].y;
   V u=s.p[i]+acc[i]*((double(g.a)/(g.a+g.b)-.5)*g.h);
   p[i]=u.x;v[i]=u.y;
  }
  calc();
 }
 void calc(){
  fill(ax,ax+64,0.f);fill(ay,ay+64,0.f);
  for(int i=0;i<64;i++)for(int j=i+1;j<64;j++){
   float a=x[j]-x[i],b=y[j]-y[i],r=.25f+(a*a+b*b),w=1.f/(64.f*r*sqrtf(r));
   ax[i]+=w*a;ay[i]+=w*b;ax[j]-=w*a;ay[j]-=w*b;
  }
 }
 double J(){double s=0;for(int i=0;i<64;i++)s+=double(x[i])*v[i]-double(y[i])*p[i];return s;}
 double step(Cell g,bool first){
  float h=g.h,c=h*(first?.5f:float(g.b)/(g.a+g.b)),d=h*(float(g.a)/(g.a+g.b));
  for(int i=0;i<64;i++){p[i]+=c*ax[i];v[i]+=c*ay[i];x[i]+=h*p[i];y[i]+=h*v[i];}
  calc();
  for(int i=0;i<64;i++){p[i]+=d*ax[i];v[i]+=d*ay[i];}
  return J();
 }
};
int main(int argc,char**argv){
 bool flag=string(argv[1])=="forecast";
 puts(flag?"seed,h,a,b,phase,base,probe":"seed,h,a,b,lag,prefix");
 for(int seed=87000;seed<87032;seed++){
  State s=init(64,seed);Orbit o;vector<Point>v;
  if(flag){o=pilot(s);v=field(o);}
  for(auto g:grid()){
   printf("%d,%.4f,%d,%d,",seed,g.h,g.a,g.b);
   double num=0,den=0;
   if(flag){
    auto est=predict(v,g);
    for(auto &l:o){
     Native z(l,g,true);double a=z.J(),b=z.step(g,false),c=z.step(g,false);
     num+=2*(b-a)*(c-b);den+=(b-a)*(b-a)+(c-b)*(c-b);
    }
    printf("%.17g,%.17g,%.17g\n",est.phase,est.base,num/den);
   }else{
    Native z(s,g,false);double prev=0,last=z.J(),prefix=0;
    for(int i=0;i<lround(4.096/g.h);i++){
     double j=z.step(g,i==0),d=j-last;num+=d*prev;den+=d*d;prev=d;last=j;
     if(i==127)prefix=num/den;
    }
    printf("%.17g,%.17g\n",num/den,prefix);
   }
  }
 }
}
