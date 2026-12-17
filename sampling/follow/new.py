from pathlib import Path as P
s=P('../adaptive.cc').read_text().replace('50401+idx','150401+idx')
i=s.index(' Row gain{}')
j=s.index(' for(int j=0;j<30;j++){\n  int r=',i)
s=s[:i]+''' Row gain{},score{};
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
''' +s[j:]
s=s.replace('int r=out.r[j];double a=0,b=0;','int r=out.r[j];if(!r){out.est[j]=out.stat[j];continue;}double a=0,b=0;').replace('switch(i){','switch(i){').replace('case 4:batch<4>(a,b,m);}', 'case 4:batch<4>(a,b,m);}return 0;')
P('adaptive.cc').write_text(s)
