#include "systems.hpp"
template<int m>void run(){
 using S=Sys<m>;
 S(850000).check();
 for(int i=0;i<160;i++){
  S a(850000+i); vector<Point> pts;
  for(int j=0;j<128;j++){a.rk(.016).field(pts);a=a.rk(.032);}
  for(int k=0;k<6;k++)for(auto r:pairs){
   double h=ldexp(.0005,k),w=r.w(),B=0,H=0,P=0,M=0,W=0;
   for(auto z:pts){
    double x=h*h*z.x;
    B+=2*z.S+z.D;H+=z.S*r.cross(0);
    P+=z.S*(K(w*x)+K((1-w)*x))+z.D*K(h*h*z.y);
    M+=z.S*r.cross(2*x);W+=2*z.S*r.cross(x);
   }
   assert(B+W>0);
   printf("%d,%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",m,i,k,r.a,r.b,H/B,(H+P)/B,(H+P+M)/B,(H+P)/(B+W),(H+P+M)/(B+W));
  }
 }
}
int main(){run<0>();run<1>();run<2>();run<3>();}
