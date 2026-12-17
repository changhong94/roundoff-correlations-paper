"""CPU complex128 constraint projection and tangent space operations."""
import numpy as np
from cpu_bfss import adjoint, comm


def solve_generator(fields, source):
    """Solve sum [Q,[Q,L]]=source in the traceless anti-Hermitian subspace."""
    source = (source - adjoint(source)) / 2
    residual = source - np.eye(len(source))*np.trace(source)/len(source)
    answer = np.zeros_like(source)
    direction = residual.copy()
    norm2 = np.vdot(residual, residual).real
    tolerance = norm2 * 1e-20
    for _ in range(100):
        if norm2 <= tolerance:
            return answer
        image = comm(fields, comm(fields, direction)).sum(axis=0)
        alpha = norm2 / np.vdot(direction, image).real
        answer += alpha * direction
        residual -= alpha * image
        new = np.vdot(residual, residual).real
        direction = residual + (new/norm2) * direction
        norm2 = new
    raise ArithmeticError('constraint solver failed to converge')


def project_velocity(q, v):
    generator = solve_generator(q, comm(q, v).sum(axis=0))
    return v - comm(q, generator)


def horizontal(q, v, dq, dv):
    # Orthogonally remove linearized Gauss violations and gauge rotations.
    fields = np.concatenate((q, v))
    normal = solve_generator(fields, (comm(q, dv) - comm(v, dq)).sum(axis=0))
    gauge = solve_generator(fields, (comm(q, dq) + comm(v, dv)).sum(axis=0))
    return dq + comm(v, normal) - comm(q, gauge), dv - comm(q, normal) - comm(v, gauge)
