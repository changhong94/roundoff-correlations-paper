import numpy as np
from warm import state

if __name__ == '__main__':
    for n, first, count in [(16,41000,16),(16,42000,32),(32,42000,16),(64,42000,16),(128,42000,16)]:
        q,v = (np.stack(x).astype('complex64') for x in zip(*(state(n,s) for s in range(first,first+count))))
        np.savez(f'init{n}_{first}.npz',q=q,v=v)
