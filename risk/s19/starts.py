import numpy as np
np.stack([np.random.default_rng(731000+j+o).standard_normal((2,16,2)) for o in [0,2000000] for j in range(160)]).astype('f').tofile('starts')
