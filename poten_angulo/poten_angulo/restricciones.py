import numpy as np

# Limites articulares reales del modelo DH [rad]
q_min = np.deg2rad([-90, -90, -90, -90])
q_max = np.deg2rad([ 90,  90,  90,  90])

# Medidas reales del robot [cm]
D1 = 11.8
D2 = 20.0
D3 = 14.3
D4 = 11.0

# Alcance aproximado desde la junta 2 hasta el efector.
# Se deja un margen pequeno para no rechazar puntos cerca del borde antes de intentar IK.
PLANAR_REACH_MAX = D2 + D3 + D4 + 2.0
Z_MIN = -5.0
Z_MAX = D1 + PLANAR_REACH_MAX + 2.0


def limitar_q(q):
    return np.clip(q, q_min, q_max)


def dentro_workspace(xd):
    """
    Validacion geometrica aproximada del workspace.

    xd = [x, y, z] en cm.
    No reemplaza a la IK: solo evita puntos claramente imposibles.
    La validacion fina se hace luego con validar_solucion().
    """
    xd = np.array(xd, dtype=float)
    if xd.shape[0] != 3:
        return False

    x, y, z = xd
    r = np.hypot(x, y)

    if z < Z_MIN or z > Z_MAX:
        return False

    # Distancia desde la junta 2, ubicada aproximadamente a altura D1.
    dist_desde_hombro = np.hypot(r, z - D1)
    return dist_desde_hombro <= PLANAR_REACH_MAX


def validar_solucion(xd, fk_func, q, tol=2.0):
    x_final = fk_func(q)
    error = np.linalg.norm(np.array(xd, dtype=float) - x_final)
    return error < tol, error
