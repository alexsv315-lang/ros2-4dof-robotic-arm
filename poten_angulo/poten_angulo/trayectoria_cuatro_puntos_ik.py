#!/usr/bin/env python3
"""
Nodo de prueba: trayectoria por TIEMPO entre CUATRO puntos cartesianos usando IK con orientacion fija.

Flujo:
1) Define cuatro puntos XYZ en cm: p1, p2, p3 y p4.
2) Calcula cinematica inversa para cada punto resolviendo [x, y, z, phi].
3) Publica primero la configuracion del punto 1.
4) Interpola suavemente P1->P2, P2->P3 y P3->P4.
5) Publica referencias articulares en /servo_angles como Float32MultiArray.

Compatible con el ESP32:
    data = [servo1, servo2, servo3, servo4] en grados de servo modelo.

Notas:
- phi_efector_deg define la orientacion deseada del efector final.
- phi = 0 deg significa efector aproximadamente horizontal en el plano radial-vertical.
- Para este robot DH, la orientacion del efector se calcula como:
      phi = (q2 - FI) + (q3 + FI2) + q4
"""

import time
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# Imports robustos: funcionan instalado con ros2 run y tambien ejecutando el archivo directo.
try:
    from poten_angulo.cinematica_directa import fk_from_q, rad_to_servo, FI, FI2
    from poten_angulo.restricciones import limitar_q, dentro_workspace, validar_solucion
except ImportError:
    from cinematica_directa import fk_from_q, rad_to_servo, FI, FI2
    from restricciones import limitar_q, dentro_workspace, validar_solucion


# =========================================================
# Utilidades de orientacion
# =========================================================

def wrap_to_pi(angle):
    """Normaliza un angulo al rango [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def phi_from_q(q):
    """
    Orientacion simplificada del efector final en el plano radial-vertical.

    Para el modelo DH usado en cinematica_directa.py:
        T2 usa theta = q2 - FI
        T3 usa theta = q3 + FI2
        T4 usa theta = q4

    Por eso:
        phi = (q2 - FI) + (q3 + FI2) + q4

    phi = 0 rad significa efector aproximadamente horizontal.
    """
    return wrap_to_pi((q[1] - FI) + (q[2] + FI2) + q[3])


def fk_pose_from_q(q):
    """
    Retorna la pose simplificada del efector: [x, y, z, phi].

    x, y, z estan en cm.
    phi esta en radianes.
    """
    xyz = fk_from_q(q)
    phi = phi_from_q(q)
    return np.array([xyz[0], xyz[1], xyz[2], phi], dtype=float)


def pose_error(pose_d, pose_actual):
    """
    Error entre pose deseada y pose actual.
    La posicion se resta directamente y el angulo se normaliza.
    """
    e = pose_d - pose_actual
    e[3] = wrap_to_pi(e[3])
    return e


# =========================================================
# IK Damped Least Squares con posicion + orientacion
# =========================================================

def numerical_jacobian_pose(q, delta=1e-6):
    """
    Jacobiano numerico para la pose [x, y, z, phi].
    Resultado: matriz 4 x n.
    """
    n = len(q)
    J = np.zeros((4, n))
    pose0 = fk_pose_from_q(q)

    for i in range(n):
        q_delta = q.copy()
        q_delta[i] += delta

        pose1 = fk_pose_from_q(q_delta)
        diff = pose1 - pose0
        diff[3] = wrap_to_pi(diff[3])

        J[:, i] = diff / delta

    return J


def ik_dls_pose(
    q0,
    pose_d,
    max_iter=500,
    pos_tol_cm=0.15,
    phi_tol_deg=2.0,
    damping=0.06,
    alpha=0.35,
    phi_weight=8.0,
):
    """
    IK por Damped Least Squares resolviendo posicion + orientacion.

    pose_d = [x_d, y_d, z_d, phi_d]
        x, y, z en cm
        phi en radianes

    phi_weight convierte el error angular en una escala comparable con cm.
    Si la orientacion no se respeta bien, puedes aumentar phi_weight.
    Si la posicion empeora mucho, puedes bajar phi_weight.
    """
    q = q0.copy().astype(float)
    phi_tol = np.deg2rad(phi_tol_deg)

    last_pos_err = None
    last_phi_err = None

    for it in range(max_iter):
        pose_actual = fk_pose_from_q(q)
        e_raw = pose_error(pose_d, pose_actual)

        pos_err = np.linalg.norm(e_raw[0:3])
        phi_err = abs(e_raw[3])
        last_pos_err = pos_err
        last_phi_err = phi_err

        if pos_err < pos_tol_cm and phi_err < phi_tol:
            print(f"[OK] IK pose convergio en {it} iteraciones")
            break

        J_raw = numerical_jacobian_pose(q)

        # Mezcla posicion [cm] y orientacion [rad] con pesos.
        W = np.diag([1.0, 1.0, 1.0, float(phi_weight)])
        e = W @ e_raw
        J = W @ J_raw

        JT = J.T
        JJt = J @ JT

        lambda_val = damping * (1.0 + np.linalg.norm(e))
        J_dls = JT @ np.linalg.solve(
            JJt + (lambda_val ** 2) * np.eye(4),
            np.eye(4),
        )

        dq = J_dls @ e

        # Evita cambios articulares demasiado grandes durante la busqueda.
        dq_norm = np.linalg.norm(dq)
        if dq_norm > 0.35:
            dq = dq / dq_norm * 0.35

        q = q + alpha * dq
        q = limitar_q(q)

        if np.linalg.norm(dq) < 1e-7:
            break

    return limitar_q(q), float(last_pos_err), float(np.rad2deg(last_phi_err))


# =========================================================
# Trayectoria quintica por tiempo
# =========================================================

def s_quintica(t, T):
    """Escalamiento suave 0->1 con velocidad y aceleracion cero al inicio y final."""
    if T <= 0.0:
        return 1.0

    tau = max(0.0, min(1.0, t / T))
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def q_to_servos(q):
    servos = [rad_to_servo(float(qi)) for qi in q]
    servos = np.clip(servos, 0.0, 180.0)
    return [float(s) for s in servos]


class TrayectoriaCuatroPuntosIK(Node):
    def __init__(self):
        super().__init__('trayectoria_cuatro_puntos_ik')

        self.pub = self.create_publisher(Float32MultiArray, 'servo_angles', 10)

        # Puntos cartesianos en cm. Conserva tus cuatro puntos de prueba.
        self.declare_parameter('p1', [20.0, 0.0, 0.0])
        self.declare_parameter('p2', [20.0, 0.0, 25.0])
        self.declare_parameter('p3', [0.0, 20.0, 25.0])
        self.declare_parameter('p4', [0.0, 20.0, 10.0])

        # Orientacion fija del efector final en grados.
        # 0 grados: efector aproximadamente horizontal.
        # Valores positivos/negativos inclinan la muneca hacia arriba/abajo segun tu montaje.
        self.declare_parameter('phi_efector_deg', -10.0)

        # Peso de la orientacion dentro del IK.
        # Aumenta si la orientacion no se mantiene; reduce si la posicion empeora.
        self.declare_parameter('phi_weight', 8.0)

        # Tolerancias de convergencia del IK.
        self.declare_parameter('pos_tol_cm', 0.15)
        self.declare_parameter('phi_tol_deg', 2.0)

        # Duracion de cada tramo: P1->P2, P2->P3 y P3->P4.
        self.declare_parameter('segment_time', 8.0)

        # Frecuencia de publicacion. 20 Hz es suficiente para tu ESP32 con ServoEasing.
        self.declare_parameter('rate_hz', 20.0)

        # Pausas por tiempo en cada punto.
        self.declare_parameter('hold_start', 5.0)      # mantener P1 antes de empezar
        self.declare_parameter('hold_waypoint', 3.0)   # pausa en P2 y P3
        self.declare_parameter('hold_end', 5.0)        # mantener P4 al final

        # Repetir la trayectoria P1->P2->P3->P4 continuamente.
        self.declare_parameter('loop_path', False)

        # Semilla inicial de IK en radianes.
        # Equivale aproximadamente a servos [90, 90, 90, 90].
        # Puedes cambiarla si la IK converge a una postura rara.
        self.q_seed = np.deg2rad([0.0, 0.0, 0.0, 0.0])

        self.get_logger().info('Nodo listo: trayectoria de cuatro puntos con IK + orientacion fija.')
        self.get_logger().info('Publicando en /servo_angles')

    def publicar_servos(self, servos):
        msg = Float32MultiArray()
        msg.data = [float(s) for s in servos]
        self.pub.publish(msg)

    def publicar_durante(self, servos, duration, rate_hz, etiqueta):
        if duration <= 0.0:
            return

        dt = 1.0 / rate_hz
        self.get_logger().info(f'Manteniendo {etiqueta} durante {duration:.1f} s')
        t0 = time.time()

        while rclpy.ok() and (time.time() - t0) < duration:
            self.publicar_servos(servos)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(dt)

    def resolver_punto(self, nombre, punto_xyz, q0):
        punto_xyz = np.array(punto_xyz, dtype=float)

        if len(punto_xyz) != 3:
            self.get_logger().error(f'{nombre} debe tener 3 valores [x, y, z]. Recibido: {punto_xyz}')
            return None

        if not dentro_workspace(punto_xyz):
            self.get_logger().error(
                f'{nombre} fuera del workspace: {punto_xyz.tolist()} cm. Movimiento cancelado.'
            )
            return None

        phi_efector_deg = float(self.get_parameter('phi_efector_deg').value)
        phi_weight = float(self.get_parameter('phi_weight').value)
        pos_tol_cm = float(self.get_parameter('pos_tol_cm').value)
        phi_tol_deg = float(self.get_parameter('phi_tol_deg').value)

        phi_deseado = np.deg2rad(phi_efector_deg)
        pose_d = np.array([
            punto_xyz[0],
            punto_xyz[1],
            punto_xyz[2],
            phi_deseado,
        ], dtype=float)

        q, _, _ = ik_dls_pose(
            q0,
            pose_d,
            pos_tol_cm=pos_tol_cm,
            phi_tol_deg=phi_tol_deg,
            phi_weight=phi_weight,
        )
        q = limitar_q(q)

        ok, error_pos = validar_solucion(punto_xyz, fk_from_q, q, tol=2.0)
        servos = q_to_servos(q)
        xyz_final = fk_from_q(q)

        phi_final = phi_from_q(q)
        error_phi = wrap_to_pi(phi_deseado - phi_final)

        self.get_logger().info(f'{nombre} objetivo XYZ: {punto_xyz.round(3).tolist()} cm')
        self.get_logger().info(f'{nombre} orientacion deseada: {phi_efector_deg:.2f} deg')
        self.get_logger().info(f'{nombre} servos calculados: {[round(s, 2) for s in servos]}')
        self.get_logger().info(f'{nombre} XYZ alcanzado por FK: {xyz_final.round(3).tolist()} cm')
        self.get_logger().info(f'{nombre} error IK posicion: {error_pos:.3f} cm')
        self.get_logger().info(f'{nombre} orientacion final: {np.rad2deg(phi_final):.2f} deg')
        self.get_logger().info(f'{nombre} error orientacion: {np.rad2deg(error_phi):.2f} deg')

        if not ok:
            self.get_logger().warn(
                f'{nombre}: error de posicion mayor a 2 cm. Prueba otro punto, otra semilla o menor phi_weight.'
            )

        if abs(np.rad2deg(error_phi)) > max(phi_tol_deg, 3.0):
            self.get_logger().warn(
                f'{nombre}: la orientacion no quedo dentro de la tolerancia. '
                f'Prueba aumentar phi_weight o cambiar phi_efector_deg.'
            )

        return q

    def mover_segmento(self, q_ini, q_fin, nombre_ini, nombre_fin, segment_time, rate_hz):
        dt = 1.0 / rate_hz
        self.get_logger().info(f'Iniciando trayectoria {nombre_ini} -> {nombre_fin} en {segment_time:.1f} s')

        t0 = time.time()
        while rclpy.ok():
            t = time.time() - t0
            if t > segment_time:
                break

            s = s_quintica(t, segment_time)
            q = q_ini + s * (q_fin - q_ini)
            servos = q_to_servos(q)

            self.publicar_servos(servos)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(dt)

        # Asegura que el ultimo comando enviado sea exactamente el punto final.
        self.publicar_servos(q_to_servos(q_fin))

    def calcular_waypoints(self):
        puntos = [
            self.get_parameter('p1').value,
            self.get_parameter('p2').value,
            self.get_parameter('p3').value,
            self.get_parameter('p4').value,
        ]

        nombres = ['P1', 'P2', 'P3', 'P4']
        q_list = []
        q_seed = self.q_seed.copy()

        self.get_logger().info('Calculando IK de los 4 puntos con orientacion fija...')
        for nombre, punto in zip(nombres, puntos):
            q = self.resolver_punto(nombre, punto, q_seed)
            if q is None:
                return None

            q_list.append(q)
            # Usar el punto anterior como semilla ayuda a mantener la misma rama/postura.
            q_seed = q.copy()

        return q_list

    def ejecutar_una_vuelta(self, q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end):
        servos_list = [q_to_servos(q) for q in q_list]

        self.publicar_durante(servos_list[0], hold_start, rate_hz, 'P1')

        for i in range(len(q_list) - 1):
            self.mover_segmento(
                q_list[i],
                q_list[i + 1],
                f'P{i + 1}',
                f'P{i + 2}',
                segment_time,
                rate_hz,
            )

            # Pausa en puntos intermedios P2 y P3.
            if i < len(q_list) - 2:
                self.publicar_durante(servos_list[i + 1], hold_waypoint, rate_hz, f'P{i + 2}')

        self.publicar_durante(servos_list[-1], hold_end, rate_hz, 'P4')

    def ejecutar(self):
        rate_hz = float(self.get_parameter('rate_hz').value)
        segment_time = float(self.get_parameter('segment_time').value)
        hold_start = float(self.get_parameter('hold_start').value)
        hold_waypoint = float(self.get_parameter('hold_waypoint').value)
        hold_end = float(self.get_parameter('hold_end').value)
        loop_path = bool(self.get_parameter('loop_path').value)

        if rate_hz <= 0.0:
            self.get_logger().error('rate_hz debe ser mayor que cero.')
            return

        if segment_time < 0.0:
            self.get_logger().error('segment_time no puede ser negativo.')
            return

        q_list = self.calcular_waypoints()
        if q_list is None:
            return

        self.get_logger().info('Resumen de waypoints articulares:')
        for i, q in enumerate(q_list, start=1):
            self.get_logger().info(f'  P{i}: servos = {[round(s, 2) for s in q_to_servos(q)]}')

        self.get_logger().info(
            f'Orientacion fija usada: {float(self.get_parameter("phi_efector_deg").value):.2f} deg'
        )

        # Pequena pausa para que se conecten los suscriptores.
        time.sleep(1.0)

        if loop_path:
            self.get_logger().info('Modo loop_path=True: repitiendo trayectoria hasta Ctrl+C.')
            while rclpy.ok():
                self.ejecutar_una_vuelta(q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end)
        else:
            self.ejecutar_una_vuelta(q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end)
            self.get_logger().info('Prueba finalizada.')


def main(args=None):
    rclpy.init(args=args)
    node = TrayectoriaCuatroPuntosIK()

    try:
        node.ejecutar()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
