#!/usr/bin/env python3
"""
Cinemática Inversa — Robot 4 DOF usando Damped Least Squares (DLS)

Requiere:
    - cinematica_directa.py (misma carpeta)

Uso:
    python3 cinematica_inversa.py
"""

import numpy as np
from cinematica_directa import fk_from_q, rad_to_servo


# =========================================================
# JACOBIANO NUMÉRICO
# =========================================================

def numerical_jacobian(fk_func, q, delta=1e-6):
    n = len(q)
    J = np.zeros((3, n))
    f0 = fk_func(q)
    
    for i in range(n):
        q_delta = q.copy()
        q_delta[i] += delta
        f1 = fk_func(q_delta)
        J[:, i] = (f1 - f0) / delta
        
    return J


# =========================================================
# IK — DAMPED LEAST SQUARES
# =========================================================

def ik_dls(fk_func, q0, xd, 
           max_iter=200,
           tol=1e-4,
           damping=0.05,
           alpha=0.5):
    
    q = q0.copy()
    history = []
    
    for i in range(max_iter):
        
        x = fk_func(q)
        e = xd - x
        err_norm = np.linalg.norm(e)
        history.append(err_norm)
        
        if err_norm < tol:
            print(f"[OK] Convergió en {i} iteraciones")
            break
        
        J = numerical_jacobian(fk_func, q)
        JT = J.T
        JJt = J @ JT
        
        # damping adaptativo
        lambda_val = damping * (1 + err_norm)
        lambda_I = (lambda_val**2) * np.eye(3)
        
        # evitar inv()
        J_dls = JT @ np.linalg.solve(JJt + lambda_I, np.eye(3))
        
        dq = J_dls @ e
        
        # limitar pasos grandes
        if np.linalg.norm(dq) > 0.5:
            dq = dq / np.linalg.norm(dq) * 0.5
        
        q = q + alpha * dq
        
        # evitar estancamiento
        if np.linalg.norm(dq) < 1e-6:
            print("[WARN] Se estancó")
            break
    
    return q, history


# =========================================================
# MAIN DE PRUEBA
# =========================================================

if __name__ == '__main__':
    
    print("=" * 50)
    print("   Cinemática Inversa — Robot 4 DOF (DLS)")
    print("=" * 50)
    
    # 🎯 posición deseada (cm)
    xd = np.array([15.0, 0.0, 20.0])
    
    print(f"\nPosición objetivo: {xd}")
    
    # configuración inicial (importante para convergencia)
    q0 = np.array([0.0, 0.0, 0.0, 0.0])
    
    # resolver IK
    q_sol, history = ik_dls(fk_from_q, q0, xd)
    
    print("\n=== RESULTADOS ===")
    print("q (rad):", q_sol)
    print("q (deg):", np.rad2deg(q_sol))
    
    # convertir a servos
    servos = [rad_to_servo(qi) for qi in q_sol]
    print("Servos (°):", servos)
    
    # verificar resultado con FK
    x_final = fk_from_q(q_sol)
    print("\nPosición alcanzada:", x_final)
    print("Error final:", np.linalg.norm(xd - x_final))
