def multiply(a, b):
    ar, ai = a
    br, bi = b
    return ar @ br - ai @ bi, ar @ bi + ai @ br


def batched_force(parts):
    batch, _, n, _ = parts[0].shape
    a, b = (x.reshape(batch, 9 * n, n) for x in parts)
    h = (a.mT, -b.mT)
    products = multiply((a, b), h)
    blocks = [p.reshape(batch, 9, n, 9, n) for p in products]
    c = [(p - p.transpose(1, 3)).reshape(batch, 9 * n, 9 * n) for p in blocks]
    y = multiply(h, c)
    r, s = (p.reshape(batch, n, 9, n).transpose(1, 2) for p in y)
    return -(r + r.mT), s.mT - s
