#define main old_main
#include "adaptive.cc"
#undef main
volatile double sink;
double weights[2][5][6];
template<int id>void bench(){
 Model<id> m;mt19937 g(671209);
 vector<int> modes={0,1,2,3,4,5,6};
 for(int rep=-1;rep<5;rep++)for(int i=32;i<40;i++){
  auto s=m.init(i);
  shuffle(modes.begin(),modes.end(),g);
  for(int code:modes){
   auto begin=chrono::steady_clock::now();double total=0;
   auto z=solve<id>(m,s,i,code==2?2:code==4?512:code==5?0:code==6?128:3);
   for(int j=0;j<30;j++){
    double f=z.est[j],h=z.stat[j];
    if(code<2)f=h+weights[code][id][j/5]*(f-h);
    if((code==2||code==3)&&abs(f-h)<=3*z.se[j])f=h;
    total+=f;
   }
   sink=total;
   auto end=chrono::steady_clock::now();
   if(rep>=0)cout<<id<<' '<<rep<<' '<<i<<' '<<code<<' '<<chrono::duration<double,milli>(end-begin).count()<<' '<<total<<'\n';
  }
 }
}
int main(){
 ifstream in("params");for(auto &a:weights)for(auto &b:a)for(auto &c:b)in>>c;
 cout<<setprecision(17);bench<0>();bench<1>();bench<2>();bench<3>();bench<4>();
}
