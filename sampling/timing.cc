#define main prior
#include "adaptive.cc"
#undef main
volatile double sink;
template<int id>void bench(){
 Model<id> m;
 mt19937 g(947632);
 vector<int> modes={0,1,2,3,128,129,103,105,106,512};
 for(int rep=-1;rep<7;rep++)for(int i=0;i<16;i++){
  int index=i<8?i:i+24;auto s=m.init(index);
  shuffle(modes.begin(),modes.end(),g);
  for(int mode:modes){
   auto begin=chrono::steady_clock::now();
   Result z=solve<id>(m,s,index,mode);
   double total=0;
   for(int j=0;j<30;j++)
    total+=mode>=1&&mode<=3&&abs(z.est[j]-z.stat[j])<=3*z.se[j]?z.stat[j]:z.est[j];
   sink=total;
   auto end=chrono::steady_clock::now();
   if(rep>=0)cout<<id<<' '<<rep<<' '<<i<<' '<<mode<<' '<<chrono::duration<double,milli>(end-begin).count()<<' '<<total<<'\n';
  }
 }
}
int main(){cout<<setprecision(17);bench<0>();bench<1>();bench<2>();bench<3>();bench<4>();}
