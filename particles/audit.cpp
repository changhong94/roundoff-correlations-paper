#define main run_sim
#include "study.cpp"
#undef main
int main(){
 for(int n:{8,32,64}){
  auto s=init(n,n==64?87000:84000);
  for(int i=0;i<n;i++){auto q=s.q[i],p=s.p[i];printf("%d %.17g %.17g %.17g %.17g\n",n,q.x,q.y,p.x,p.y);}
 }
}
