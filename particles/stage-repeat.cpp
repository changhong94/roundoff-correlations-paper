#define main original
#include "study.cpp"
#undef main
struct Method{int a,b;double w;};
const Method family[]={{1,1,.5},{1,2,1./3},{2,3,.4},{3,5,.375},{4,5,4./9},{0,0,2*.1931833275037836}};
inline double kernel(double z){z-=floor(z);return 1-6*z*(1-z);}
struct Scale {
 double w,coef,cross;
 bool odd;
 Scale(Method m):w(m.w),coef(m.a?1./(m.a*m.b):0),cross(m.a?m.a*m.b/double(m.a+m.b):0),odd((m.a+m.b)%2){}
 double pair(double z)const{return coef*kernel(odd*.5+cross*z);}
 double rate(Point p,double H)const{
  double x=p.X*H*H,y=p.Y*H*H*.5;
  double sum=0;
  for(int l=0;l<32;l++){
   double kick=kernel(l*w*x)+kernel(l*(1-w)*x)+pair((l+.5)*x)+pair((l-.5)*x);
   double drift=2*kernel(l*y)+kernel((l+1-w)*y)+kernel((l-1+w)*y);
   sum+=(p.S*kick+p.D*drift)*(l?2*(1-l/32.):1);
  }
  return sum;
 }
};
double energy(const State&s){
 double e=0;for(int i=0;i<s.size();i++){
  e+=.5*s.p[i].dot(s.p[i]);
  for(int j=0;j<i;j++){V d=s.q[i]-s.q[j];e-=1./(s.size()*sqrt(.25+d.dot(d)));}
 }return e;
}
int main(int argc,char**argv){
 int n=atoi(argv[2]);
 bool predict=string(argv[1])=="forecast";assert(predict||string(argv[1])=="target");
 puts(predict?"seed,h,method,rate,pilot_ms,reduce_ms":"seed,h,method,obs,qerr,energy,ms");
 for(int seed=86000;seed<86064;seed++){
  State origin=init(n,seed);vector<Point> field0;
  double pt=0;
  if(predict)pt=ms([&](){field0=field(pilot(origin));return field0[0].X;});
  for(double h:{.0005,.001,.002,.004,.008,.016}){
   double H=2*h;int steps=lround(4.096/H);
   State ref=origin;
   if(!predict)for(int i=0;i<2*steps;i++)ref=rk(ref,h);
   for(int k=0;k<6;k++){
    Method m=family[k];double w=m.w;
    if(predict){
     Scale calc(m);double sum=0;
     double ct=ms([&](){for(auto p:field0)sum+=calc.rate(p,H);return sum;});
     printf("%d,%.6g,%d,%.17g,%.9g,%.9g\n",seed,h,k,sum/(128*12.),pt,ct);
    }else{
     State s=origin;Vec a(n);double block=0,last=s.J();
     double t=ms([&](){
      force(s,a);
      auto kick=[&](double g){for(int i=0;i<n;i++)s.p[i]=(s.p[i]+a[i]*g).round32();};
      auto drift=[&](){for(int i=0;i<n;i++)s.q[i]=(s.q[i]+s.p[i]*h).round32();force(s,a);};
      for(int j=0;j<steps;j++){
       kick(H*w*(j?1:.5));drift();kick(H*(1-w));drift();
       if(j%32==31){double now=s.J();block+=(now-last)*(now-last);last=now;}
      }
      // diagnostic time is before next boundary; readout adds a double half kick of zero torque
      for(int i=0;i<n;i++)s.p[i]=s.p[i]+a[i]*(H*w*.5);
      return block;
     });
     double dx=0;for(int i=0;i<n;i++){V d=s.q[i]-ref.q[i];dx+=d.dot(d);}
     printf("%d,%.6g,%d,%.17g,%.17g,%.17g,%.9g\n",seed,h,k,block/steps,sqrt(dx/n),abs(energy(s)-energy(origin)),t);
    }
   }
  }
 }
}
