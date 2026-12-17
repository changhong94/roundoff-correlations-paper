#include "systems.hpp"
template<int m>void run(){
 for(int i: {0,64,159}){
 Sys<m> a(850000+i),pilot=a;
 vector<Point> v;
 for(int t=0;t<128;t++){pilot.rk(.016).field(v);pilot=pilot.rk(.032);}
 for(int k=0;k<6;k++)for(auto r:pairs){
 double h=ldexp(.0005,k),w=r.w(),num=0,den=0;
 for(auto z:v){
 double x=h*h*z.x;
 num+=z.S*(K(w*x)+K((1-w)*x)+r.cross(0)+r.cross(2*x))+z.D*K(h*h*z.y);
 den+=z.S*(2+2*r.cross(x))+z.D;}
 vector<L> seq;
 auto s=a;typename Sys<m>::A f;
 s.force(f);seq.push_back(s.charge());
 for(int j=0;j<lround(4.096/h);j++){
 s.step(f,h,w,j==0);
 auto t=s;
 for(int k=0;k<t.M;k++)t.p[k]+=h*(.5-w)*f[k];
 seq.push_back(t.charge());}
 double top=0,bot=0;
 for(int j=1;j<(int)seq.size();j++){
 auto d=seq[j]-seq[j-1];bot+=dot(d,d);
 if(j>1)top+=dot(d,seq[j-1]-seq[j-2]);}
 printf("%.17g,%.17g\n",num/den,top/bot);
 }}
}
int main(){run<0>();run<1>();run<2>();run<3>();}
