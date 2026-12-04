#!/usr/bin/env python3
"""
Cinemática Directa — Robot de 4 DOF (DH)
Conversión de MATLAB a Python para uso con ROS2 (Ubuntu Humble)

Dependencias:
    pip install numpy matplotlib

Uso standalone:
    python3 cinematica_directa.py

Como módulo en ROS2:
    from cinematica_directa import forward_kinematics, servo_to_rad, rad_to_servo
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# =========================================================
# MEDIDAS REALES (cm)
# =========================================================
D1 = 11.8
D2 = 20.0
D3 = 14.3
D4 = 11.0

FI  = np.deg2rad(77)   # offset de inclinación física del brazo (eslabón 2)
FI2 = np.deg2rad(62)   # offset de inclinación física del brazo (eslabón 3)


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================

def servo_to_rad(servo_deg: float) -> float:
    """
    Convierte grados de servo (0–180°) a ángulo DH en radianes.
      servo = 0°   →  q = -π/2
      servo = 90°  →  q =  0     ← cero del modelo DH
      servo = 180° →  q = +π/2
    """
    servo_clamped = float(np.clip(servo_deg, 0, 180))
    if abs(servo_clamped - servo_deg) > 1e-6:
        print(f"[WARN] Servo {servo_deg:.1f}° fuera de rango → recortado a {servo_clamped:.1f}°")
    return np.deg2rad(servo_clamped - 90)


def rad_to_servo(theta_rad: float) -> float:
    """
    Convierte ángulo DH (rad) a grados de servo (0–180°).
    Útil para la cinemática inversa.
    """
    return np.rad2deg(theta_rad) + 90


def dh_matrix(d: float, theta: float, a: float, alpha: float) -> np.ndarray:
    """
    Retorna la matriz de transformación homogénea DH (4x4).

    Parámetros:
        d     : desplazamiento a lo largo de z_{i-1}
        theta : rotación alrededor de z_{i-1}
        a     : longitud del eslabón (desplazamiento a lo largo de x_i)
        alpha : ángulo de torsión (rotación alrededor de x_i)
    """
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array([
        [ct,  -ca*st,  sa*st,  a*ct],
        [st,   ca*ct, -sa*ct,  a*st],
        [0,    sa,     ca,     d   ],
        [0,    0,      0,      1   ]
    ])


# =========================================================
# CINEMÁTICA DIRECTA
# =========================================================

def forward_kinematics(servo1: float, servo2: float,
                       servo3: float, servo4: float,
                       verbose: bool = True) -> dict:
    """
    Calcula la cinemática directa del robot dado los ángulos de servo.

    Parámetros:
        servo1..4 : ángulos de servo en grados (0–180°)
        verbose   : si True, imprime los resultados en consola

    Retorna un dict con:
        'T01', 'T02', 'T03', 'T04' : matrices de transformación homogénea
        'joints'                   : array (3,5) con las posiciones de cada junta
        'end_effector'             : array (3,) con la posición XYZ del efector
        'q'                        : array (4,) con los ángulos DH en radianes
    """
    # Conversión servo → DH
    q1 = servo_to_rad(servo1)
    q2 = servo_to_rad(servo2)
    q3 = servo_to_rad(servo3)
    q4 = servo_to_rad(servo4)

    if verbose:
        print("\n=== Conversión servo → DH ===")
        for i, (sv, q) in enumerate(zip([servo1, servo2, servo3, servo4],
                                         [q1, q2, q3, q4]), start=1):
            print(f"  Servo{i} = {sv:.1f}°  →  q{i} = {np.rad2deg(q):.2f}°  ({q:.4f} rad)")

    # Matrices DH individuales
    T1 = dh_matrix(D1,  q1,           0,   -np.pi/2)
    T2 = dh_matrix(0,   q2 - FI,      D2,   0)
    T3 = dh_matrix(0,   q3 + FI2,     D3,   0)
    T4 = dh_matrix(0,   q4,           D4,   0)

    # Transformaciones acumuladas
    T01 = T1
    T02 = T1 @ T2
    T03 = T1 @ T2 @ T3
    T04 = T1 @ T2 @ T3 @ T4

    # Posición del efector final
    end_effector = T04[:3, 3]

    if verbose:
        print("\n=== Posición del efector final ===")
        print(f"  X = {end_effector[0]:.2f} cm")
        print(f"  Y = {end_effector[1]:.2f} cm")
        print(f"  Z = {end_effector[2]:.2f} cm")

    # Puntos de cada junta (columna = junta)
    origin = np.array([0, 0, 0, 1])
    P0 = origin[:3]
    P1 = T01[:3, 3]
    P2 = T02[:3, 3]
    P3 = T03[:3, 3]
    P4 = T04[:3, 3]
    joints = np.column_stack([P0, P1, P2, P3, P4])  # shape (3, 5)

    return {
        'T01': T01,
        'T02': T02,
        'T03': T03,
        'T04': T04,
        'joints': joints,
        'end_effector': end_effector,
        'q': np.array([q1, q2, q3, q4])
    }


# =========================================================
# VISUALIZACIÓN
# =========================================================

def draw_frame(ax, T: np.ndarray, L: float, label: str):
    """Dibuja un sistema de referencia (ejes X=rojo, Y=verde, Z=azul)."""
    origin = T[:3, 3]
    for vec, color in zip(T[:3, :3].T, ['r', 'g', 'b']):
        ax.quiver(*origin, *(vec * L), color=color, linewidth=1.5,
                  arrow_length_ratio=0.25)
    ax.text(origin[0], origin[1], origin[2] + L * 0.15,
            f'{{{label}}}', fontweight='bold', fontsize=8, color='#222222')


def draw_joint(ax, p: np.ndarray, radius: float, height: float):
    """
    Dibuja un cilindro orientado a lo largo del eje Z global en la posición p.
    radius y height están en las mismas unidades que el robot (cm).
    """
    theta = np.linspace(0, 2 * np.pi, 30)
    # Tapa inferior y superior
    for z_offset in [0, height]:
        circle_x = radius * np.cos(theta) + p[0]
        circle_y = radius * np.sin(theta) + p[1]
        circle_z = np.full_like(theta, p[2] + z_offset)
        ax.plot(circle_x, circle_y, circle_z, color='#cc3333', linewidth=0.8)

    # Superficie lateral
    z_vals = np.array([0.0, height])
    X = radius * np.outer(np.cos(theta), np.ones(2)) + p[0]
    Y = radius * np.outer(np.sin(theta), np.ones(2)) + p[1]
    Z = np.outer(np.ones_like(theta), z_vals)   + p[2]
    ax.plot_surface(X, Y, Z, color='#cc3333', alpha=0.75,
                    edgecolor='none', linewidth=0)


def visualize(result: dict):
    """Visualiza el robot en 3D con proporciones correctas."""
    from matplotlib.lines import Line2D

    joints = result['joints']   # shape (3, 5)
    transforms = [np.eye(4), result['T01'], result['T02'],
                  result['T03'], result['T04']]

    # --- Proporciones relativas al eslabón más corto real ---
    min_link = min(D1, D2, D3, D4)   # 11 cm (D4)
    total_reach = D1 + D2 + D3 + D4  # ~57 cm

    JOINT_RADIUS = min_link * 0.20   # ≈ 0.6 cm  — visible pero discreto
    JOINT_HEIGHT = min_link * 0.30   # ≈ 0.9 cm
    FRAME_L      = min_link * 0.80   # ≈ 2.4 cm  — flechas cortas y proporcionales

    # --- Figura ---
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X (cm)', labelpad=6)
    ax.set_ylabel('Y (cm)', labelpad=6)
    ax.set_zlabel('Z (cm)', labelpad=6)
    ax.set_title('Robot DH — Cinemática Directa', pad=12, fontsize=13)
    ax.view_init(elev=30, azim=45)

    # Eslabones (línea gruesa negra)
    ax.plot3D(*joints, '-', color='#1a1a1a', linewidth=3, zorder=3)

    # Juntas y marcos de referencia
    for i, (T, label) in enumerate(zip(transforms, ['0', '1', '2', '3', '4'])):
        p = joints[:, i]
        draw_joint(ax, p, JOINT_RADIUS, JOINT_HEIGHT)
        draw_frame(ax, T, FRAME_L, label)

    # Efector final
    ef = result['end_effector']
    ax.scatter(*ef, color='gold', s=120, edgecolors='#888800',
               linewidths=1, zorder=6, label='Efector')

    # --- Límites de ejes iguales (aspecto 1:1:1) ---
    all_pts = joints  # (3, 5)
    mid = all_pts.mean(axis=1)
    half = total_reach * 0.55   # margen generoso
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)

    # Leyenda
    legend_elems = [
        Line2D([0], [0], color='#1a1a1a', linewidth=2.5, label='Eslabones'),
        Line2D([0], [0], color='r',       linewidth=1.5, label='Eje X'),
        Line2D([0], [0], color='g',       linewidth=1.5, label='Eje Y'),
        Line2D([0], [0], color='b',       linewidth=1.5, label='Eje Z'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gold',
               markeredgecolor='#888800', markersize=9, label='Efector'),
    ]
    ax.legend(handles=legend_elems, loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.show()


# =========================================================
# MAIN
# =========================================================

def pedir_angulo(nombre: str, default: float) -> float:
    """Pide un ángulo de servo por consola, con valor por defecto."""
    while True:
        entrada = input(f"  {nombre} (0-180 grados) [Enter = {default}]: ").strip()
        if entrada == '':
            return default
        try:
            val = float(entrada)
            if 0.0 <= val <= 180.0:
                return val
            else:
                print("    [!] Valor fuera de rango. Ingresa entre 0 y 180.")
        except ValueError:
            print("    [!] Entrada invalida. Escribe un numero.")

def fk_from_q(q):
    """
    Cinemática directa usando ángulos DH (rad)

    Entrada:
        q = [q1, q2, q3, q4]

    Salida:
        posición XYZ del efector final
    """
    q1, q2, q3, q4 = q

    T1 = dh_matrix(D1,  q1,           0,   -np.pi/2)
    T2 = dh_matrix(0,   q2 - FI,      D2,   0)
    T3 = dh_matrix(0,   q3 + FI2,     D3,   0)
    T4 = dh_matrix(0,   q4,           D4,   0)

    T = T1 @ T2 @ T3 @ T4

    return T[:3, 3]
    
if __name__ == '__main__':
    print("=" * 48)
    print("   Cinematica Directa --- Robot 4 DOF (DH)")
    print("=" * 48)
    print("Ingresa los angulos de servo (presiona Enter")
    print("para usar el valor por defecto entre [ ]).\n")

    while True:
        s1 = pedir_angulo("Servo 1 - Base   ", 90)
        s2 = pedir_angulo("Servo 2 - Hombro ",  0)
        s3 = pedir_angulo("Servo 3 - Codo   ", 180)
        s4 = pedir_angulo("Servo 4 - Muneca ", 90)

        result = forward_kinematics(s1, s2, s3, s4, verbose=True)
        visualize(result)

        print()
        otra = input("Calcular otra posicion? (s/n) [s]: ").strip().lower()
        if otra in ('n', 'no'):
            print("\nCerrando. Hasta luego!")
            break
        print()
