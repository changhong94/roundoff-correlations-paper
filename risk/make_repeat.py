from pathlib import Path as P
s=P('adaptive.cc').read_text().replace('Row est{}','Row den{},num{},est{}')
s=s.replace(' int perm[H][16];',' /*defer*/ int perm[H][16];')
s=s.replace(' auto cell=', ' auto calc=')
s=s.replace(' Row va{},', ''' vector<array<Term,512>> tab2(30);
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
  Row va{},''')
s=s.replace('double den=max(.5*B,B+4*(sb[j]+b));','out.den[j]=B+4*(sb[j]+b);out.num[j]=out.stat[j]*B+4*(sa[j]+a);double den=max(.5*B,out.den[j]);')
s=s.replace('den=max(den,.5*B);','out.den[j]=den;out.num[j]=out.stat[j]*B+sa[j]+14.*a/r;den=max(den,.5*B);')
s=s.replace(' assert(out.visits==3840);',''' assert(out.visits==3840);
 for(int j=0;j<30;j++){
  double f=F[j],s=out.stat[j],raw=out.est[j],end=abs(raw-s)>3*out.se[j]?raw:s;
  double stop=!out.r[j]?s-f:0;
  double exactD=out.r[j]?out.num[j]/denom[j]-f:0;
  double linear=out.r[j]?(out.num[j]-f*out.den[j])/denom[j]:0;
  double vals[]={f,end,stop,linear,raw-f-stop-linear,end-raw,exactD,double(out.r[j]&&out.den[j]<.5*B)};
  cout.write((char*)vals,sizeof(vals));
 }
 }
 }''')
s=s.replace('  for(int j=0;j<30;j++)cout<<z.est[j]', '  for(int j=0;j<0;j++)cout<<z.est[j]')
P('repeat.cc').write_text(s)
