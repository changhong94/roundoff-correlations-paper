from pathlib import Path
import subprocess,sys
r=Path(__file__).resolve().parent
src=(r/'check.py').read_text().replace('round(4)','round(3)').replace('Path(__file__).resolve().parent',repr(r.as_posix()))
out=subprocess.check_output([sys.executable,'-c','from pathlib import Path\n'+src.replace('r='+repr(r.as_posix()),'r=Path('+repr(r.as_posix())+')')],text=True)
for i,line in enumerate(out.splitlines()):
 v=[float(x) for x in line.split('[')[-1].strip('] ').split()]
 assert len(v)==3
 if i%2==0:row='['+['Kepler','Rotors','Chain','Ring','Field'][i//4]+'],['+'AB'[i//2%2]+']'
 row+=(',[%+.3f (%+.3f, %+.3f)]'%tuple(v)).replace('-','−').replace('+0.','+.').replace('−0.','−.')
 if i%2:print(row+(',' if i<19 else ')'))
