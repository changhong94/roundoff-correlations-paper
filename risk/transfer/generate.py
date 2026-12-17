from pathlib import Path
s=Path('orig.cc').read_text()
s=s[:s.index(' double corr')]+s[s.index(' void observe'):s.index(' void run(')]+'};\n'
s=s.replace('850000+id*1000+i%160+2000000*(i/160)','(i<32?850000+i:10850000+i-32)+id*1000')
Path('model.hpp').write_text(s)
import numpy as np
np.stack([np.random.default_rng(i).normal(size=(2,16,2)) for i in list(range(731000,731032))+list(range(10731000,10731160))]).astype('f').tofile('starts')
