#!/usr/bin/env python3
"""
Simulacion de trayectoria con 9 puntos cartesianos y eventos de garra.

Flujo del nodo:
1) Define 9 puntos XYZ del efector final en cm.
2) Calcula IK para cada punto con orientacion fija del efector.
3) Genera una trayectoria suave por tramos usando escalamiento quintico.
4) Publica JointState para visualizar en RViz.
5) Publica tambien /servo_angles con 5 valores:
       [servo1, servo2, servo3, servo4, garra]

Eventos configurados por defecto:
- Al llegar al P2: cerrar garra.
- Al llegar al P6: abrir garra.

Este nodo es para simulacion/prueba. No necesita ESP32 conectado.
"""

import time
from typing import Dict, List, Optional

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray

# Imports robustos: funcionan instalado con ros2 run y tambien ejecutando el archivo directo.
try:
    from poten_angulo.cinematica_directa import fk_from_q, rad_to_servo, FI, FI2
    from poten_angulo.restricciones import limitar_q, dentro_workspace, validar_solucion
except ImportError:
    from cinematica_directa import fk_from_q, rad_to_servo, FI, FI2
    from restricciones import limitar_q, dentro_workspace, validar_solucion


# =========================================================
# Utilidades de orientacion e IK
# =========================================================

def wrap_to_pi(angle: float) -> float:
    """Normaliza un angulo al rango [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def phi_from_q(q: np.ndarray) -> float:
    """
    Orientacion simplificada del efector final en el plano radial-vertical.

    Para el modelo DH del paquete:
        T2 usa theta = q2 - FI
        T3 usa theta = q3 + FI2
        T4 usa theta = q4

    Por eso:
        phi = (q2 - FI) + (q3 + FI2) + q4
    """
    return wrap_to_pi((q[1] - FI) + (q[2] + FI2) + q[3])


def fk_pose_from_q(q: np.ndarray) -> np.ndarray:
    """Retorna [x, y, z, phi]. x,y,z en cm; phi en rad."""
    xyz = fk_from_q(q)
    return np.array([xyz[0], xyz[1], xyz[2], phi_from_q(q)], dtype=float)


def pose_error(pose_d: np.ndarray, pose_actual: np.ndarray) -> np.ndarray:
    """Error de pose. El error angular se normaliza."""
    e = pose_d - pose_actual
    e[3] = wrap_to_pi(e[3])
    return e


def numerical_jacobian_pose(q: np.ndarray, delta: float = 1e-6) -> np.ndarray:
    """Jacobiano numerico para pose [x, y, z, phi]. Resultado 4 x 4."""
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
    q0: np.ndarray,
    pose_d: np.ndarray,
    max_iter: int = 700,
    pos_tol_cm: float = 0.30,
    phi_tol_deg: float = 4.0,
    damping: float = 0.06,
    alpha: float = 0.35,
    phi_weight: float = 6.0,
):
    """
    IK por Damped Least Squares resolviendo posicion + orientacion.

    pose_d = [x_d, y_d, z_d, phi_d]
        x, y, z en cm
        phi en radianes
    """
    q = q0.copy().astype(float)
    phi_tol = np.deg2rad(phi_tol_deg)

    last_pos_err = None
    last_phi_err = None

    for _ in range(max_iter):
        pose_actual = fk_pose_from_q(q)
        e_raw = pose_error(pose_d, pose_actual)

        pos_err = np.linalg.norm(e_raw[0:3])
        phi_err = abs(e_raw[3])
        last_pos_err = pos_err
        last_phi_err = phi_err

        if pos_err < pos_tol_cm and phi_err < phi_tol:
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

        # Evita saltos articulares grandes durante la busqueda.
        dq_norm = np.linalg.norm(dq)
        if dq_norm > 0.35:
            dq = dq / dq_norm * 0.35

        q = q + alpha * dq
        q = limitar_q(q)

        if np.linalg.norm(dq) < 1e-7:
            break

    return limitar_q(q), float(last_pos_err), float(np.rad2deg(last_phi_err))


# =========================================================
# Trayectoria suave por tramos
# =========================================================

def s_quintica(t: float, T: float) -> float:
    """Escalamiento 0->1 con velocidad y aceleracion cero al inicio/final."""
    if T <= 0.0:
        return 1.0

    tau = max(0.0, min(1.0, t / T))
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def q_to_servos(q: np.ndarray) -> List[float]:
    """Convierte q del modelo DH a grados de servo modelo."""
    servos = [rad_to_servo(float(qi)) for qi in q]
    servos = np.clip(servos, 0.0, 180.0)
    return [float(s) for s in servos]


class TrayectoriaNuevePuntosSim(Node):
    """Nodo de simulacion para RViz y prueba de /servo_angles con garra."""

    def __init__(self):
        super().__init__('trayectoria_nueve_puntos_sim')

        self.servo_pub = self.create_publisher(Float32MultiArray, 'servo_angles', 10)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        # Topic auxiliar para verificar que realmente se estan creando puntos intermedios.
        # Formato: [segmento, muestra, total_muestras, servo1, servo2, servo3, servo4, garra]
        self.debug_pub = self.create_publisher(Float32MultiArray, 'trayectoria_debug', 10)

        # Nueve puntos arbitrarios en cm. Estan dentro del workspace del modelo.
        # P2 es el punto donde se cierra la garra.
        # P6 es el punto donde se abre la garra.
        self.declare_parameter('p1', [30.0, 0.0, 15.0])
        self.declare_parameter('p2', [32.0, 0.0, 15.0])
        self.declare_parameter('p3', [32.0, 0.0, 25.0])
        self.declare_parameter('p4', [0.0, 32.0, 25.0])
        self.declare_parameter('p5', [0.0, 32.0, 15.0])
        self.declare_parameter('p6', [0.0, 30.0, 15.0])
        self.declare_parameter('p7', [0.0, 30.0, 25.0])
        self.declare_parameter('p8', [30.0, 0.0, 25.0])
        self.declare_parameter('p9', [32.0, 0.0, 25.0])

        # Orientacion fija del efector final.
        self.declare_parameter('phi_efector_deg', -10.0)
        self.declare_parameter('phi_weight', 6.0)
        self.declare_parameter('pos_tol_cm', 0.30)
        self.declare_parameter('phi_tol_deg', 4.0)

        # Parametros temporales de simulacion.
        self.declare_parameter('segment_time', 3.0)
        self.declare_parameter('rate_hz', 30.0)
        # Los puntos intermedios se calculan explicitamente como:
        # muestras = segment_time * rate_hz + 1.
        # Ejemplo: 3 s * 30 Hz + 1 = 91 muestras por tramo.
        self.declare_parameter('log_intermediate_points', True)
        self.declare_parameter('log_every_n_samples', 15)
        self.declare_parameter('hold_start', 1.0)
        self.declare_parameter('hold_waypoint', 0.5)
        self.declare_parameter('hold_end', 1.5)
        self.declare_parameter('gripper_wait', 1.0)
        self.declare_parameter('loop_path', False)

        # Parametros de garra.
        self.declare_parameter('garra_abierta_deg', 80.0)
        self.declare_parameter('garra_cerrada_deg', 20.0)
        self.declare_parameter('garra_inicia_abierta', True)

        # Eventos: llegar a P2 -> cerrar; llegar a P6 -> abrir.
        # Los indices son 1-based para que coincidan con P1, P2, ..., P9.
        self.gripper_events: Dict[int, str] = {
            2: 'cerrar',
            6: 'abrir',
        }

        # Semilla inicial de IK: servos [90, 90, 90, 90].
        self.q_seed = np.deg2rad([0.0, 0.0, 0.0, 0.0])

        self.get_logger().info('Simulacion lista: 9 puntos + eventos de garra.')
        self.get_logger().info('Ahora SI se generan puntos intermedios por cada tramo Pk -> Pk+1.')
        self.get_logger().info('Publica /joint_states para RViz, /servo_angles con 5 valores y /trayectoria_debug.')
        self.get_logger().info('Evento P2: cerrar garra. Evento P6: abrir garra.')

    # =====================================================
    # Lectura de parametros y publicaciones
    # =====================================================

    def get_gripper_angles(self):
        abierta = float(self.get_parameter('garra_abierta_deg').value)
        cerrada = float(self.get_parameter('garra_cerrada_deg').value)
        return abierta, cerrada

    def initial_gripper(self) -> float:
        abierta, cerrada = self.get_gripper_angles()
        if bool(self.get_parameter('garra_inicia_abierta').value):
            return abierta
        return cerrada

    def get_waypoint_params(self) -> List[List[float]]:
        return [self.get_parameter(f'p{i}').value for i in range(1, 10)]

    def publicar_estado(
        self,
        q: np.ndarray,
        garra_deg: float,
        etiqueta: Optional[str] = None,
        segmento: Optional[int] = None,
        muestra: Optional[int] = None,
        total_muestras: Optional[int] = None,
    ):
        """Publica simultaneamente joint_states, servo_angles y debug opcional."""
        now = self.get_clock().now().to_msg()

        joint_msg = JointState()
        joint_msg.header.stamp = now
        joint_msg.name = ['joint1', 'joint2', 'joint3', 'joint4']
        joint_msg.position = [float(x) for x in q]
        self.joint_pub.publish(joint_msg)

        servo_msg = Float32MultiArray()
        servos = q_to_servos(q)
        servo_msg.data = servos + [float(garra_deg)]
        self.servo_pub.publish(servo_msg)

        if segmento is not None and muestra is not None and total_muestras is not None:
            debug_msg = Float32MultiArray()
            debug_msg.data = [
                float(segmento),
                float(muestra),
                float(total_muestras),
                servos[0],
                servos[1],
                servos[2],
                servos[3],
                float(garra_deg),
            ]
            self.debug_pub.publish(debug_msg)

        if etiqueta is not None:
            self.get_logger().info(
                f'{etiqueta} -> servos {[round(x, 1) for x in servo_msg.data[:4]]}, '
                f'garra {servo_msg.data[4]:.1f} deg'
            )

    def publicar_durante(self, q: np.ndarray, garra_deg: float, duration: float, rate_hz: float, etiqueta: str):
        if duration <= 0.0:
            self.publicar_estado(q, garra_deg, etiqueta)
            return

        dt = 1.0 / rate_hz
        t0 = time.time()
        first_log = True

        while rclpy.ok() and (time.time() - t0) < duration:
            self.publicar_estado(q, garra_deg, etiqueta if first_log else None)
            first_log = False
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(dt)

    # =====================================================
    # IK de puntos y movimiento
    # =====================================================

    def resolver_punto(self, nombre: str, punto_xyz, q0: np.ndarray):
        punto_xyz = np.array(punto_xyz, dtype=float)

        if len(punto_xyz) != 3:
            self.get_logger().error(f'{nombre} debe tener 3 valores [x, y, z]. Recibido: {punto_xyz}')
            return None

        if not dentro_workspace(punto_xyz):
            self.get_logger().error(f'{nombre} fuera del workspace: {punto_xyz.tolist()} cm')
            return None

        phi_efector_deg = float(self.get_parameter('phi_efector_deg').value)
        phi_weight = float(self.get_parameter('phi_weight').value)
        pos_tol_cm = float(self.get_parameter('pos_tol_cm').value)
        phi_tol_deg = float(self.get_parameter('phi_tol_deg').value)

        pose_d = np.array([
            punto_xyz[0],
            punto_xyz[1],
            punto_xyz[2],
            np.deg2rad(phi_efector_deg),
        ], dtype=float)

        q, _, _ = ik_dls_pose(
            q0,
            pose_d,
            pos_tol_cm=pos_tol_cm,
            phi_tol_deg=phi_tol_deg,
            phi_weight=phi_weight,
        )
        q = limitar_q(q)

        ok, error_pos = validar_solucion(punto_xyz, fk_from_q, q, tol=2.5)
        xyz_final = fk_from_q(q)
        phi_final = phi_from_q(q)
        error_phi = wrap_to_pi(np.deg2rad(phi_efector_deg) - phi_final)

        self.get_logger().info(f'{nombre} XYZ objetivo: {punto_xyz.round(3).tolist()} cm')
        self.get_logger().info(f'{nombre} servos IK: {[round(s, 2) for s in q_to_servos(q)]}')
        self.get_logger().info(f'{nombre} XYZ FK: {xyz_final.round(3).tolist()} cm | error {error_pos:.3f} cm')
        self.get_logger().info(f'{nombre} orientacion: {np.rad2deg(phi_final):.2f} deg | error {np.rad2deg(error_phi):.2f} deg')

        if not ok:
            self.get_logger().warn(f'{nombre}: error de posicion mayor a 2.5 cm. Revisa el punto o la orientacion.')

        return q

    def calcular_waypoints(self):
        puntos = self.get_waypoint_params()
        q_list = []
        q_seed = self.q_seed.copy()

        self.get_logger().info('Calculando IK de los 9 puntos...')
        for i, punto in enumerate(puntos, start=1):
            q = self.resolver_punto(f'P{i}', punto, q_seed)
            if q is None:
                return None
            q_list.append(q)
            # Usar el punto anterior como semilla ayuda a mantener la misma postura.
            q_seed = q.copy()

        return q_list

    def generar_puntos_intermedios(
        self,
        q_ini: np.ndarray,
        q_fin: np.ndarray,
        segment_time: float,
        rate_hz: float,
    ) -> List[np.ndarray]:
        """
        Genera explicitamente las muestras intermedias entre dos puntos articulares.

        No se envia solamente q_ini y q_fin. Para cada tramo se crea una lista:
            q[0], q[1], ..., q[N-1]
        usando escalamiento quintico s(t).
        """
        total_muestras = max(2, int(round(segment_time * rate_hz)) + 1)
        muestras: List[np.ndarray] = []

        for k in range(total_muestras):
            t = (k / (total_muestras - 1)) * segment_time
            s = s_quintica(t, segment_time)
            q = q_ini + s * (q_fin - q_ini)
            muestras.append(q)

        return muestras

    def mover_segmento(
        self,
        q_ini: np.ndarray,
        q_fin: np.ndarray,
        garra_deg: float,
        nombre_ini: str,
        nombre_fin: str,
        segment_time: float,
        rate_hz: float,
        segmento_idx: int,
    ):
        dt = 1.0 / rate_hz
        log_intermediate = bool(self.get_parameter('log_intermediate_points').value)
        log_every = max(1, int(self.get_parameter('log_every_n_samples').value))

        muestras = self.generar_puntos_intermedios(q_ini, q_fin, segment_time, rate_hz)
        total = len(muestras)

        self.get_logger().info(
            f'Tramo {segmento_idx}: {nombre_ini} -> {nombre_fin} | '
            f'{total} muestras generadas | garra {garra_deg:.1f} deg'
        )

        for k, q in enumerate(muestras, start=1):
            if not rclpy.ok():
                break

            etiqueta = None
            if log_intermediate and (k == 1 or k == total or k % log_every == 0):
                etiqueta = f'Tramo {segmento_idx} muestra {k}/{total}'

            self.publicar_estado(
                q,
                garra_deg,
                etiqueta=etiqueta,
                segmento=segmento_idx,
                muestra=k,
                total_muestras=total,
            )
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(dt)

        self.publicar_estado(q_fin, garra_deg, f'{nombre_fin} alcanzado')

    def ejecutar_evento_garra(self, punto_idx: int, q_actual: np.ndarray, garra_actual: float, rate_hz: float):
        accion = self.gripper_events.get(punto_idx)
        if accion is None:
            return garra_actual

        abierta, cerrada = self.get_gripper_angles()
        espera = float(self.get_parameter('gripper_wait').value)

        if accion == 'cerrar':
            nueva_garra = cerrada
            self.get_logger().info(f'Evento en P{punto_idx}: CERRAR garra')
        elif accion == 'abrir':
            nueva_garra = abierta
            self.get_logger().info(f'Evento en P{punto_idx}: ABRIR garra')
        else:
            self.get_logger().warn(f'Evento de garra no reconocido en P{punto_idx}: {accion}')
            return garra_actual

        self.publicar_durante(q_actual, nueva_garra, espera, rate_hz, f'P{punto_idx} evento garra')
        return nueva_garra

    # =====================================================
    # Ejecucion completa
    # =====================================================

    def ejecutar_una_vuelta(self, q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end):
        garra_actual = self.initial_gripper()

        # P1 inicial
        self.publicar_durante(q_list[0], garra_actual, hold_start, rate_hz, 'P1 inicio')

        # Ejecutar P1->P2, P2->P3, ..., P8->P9
        for idx in range(len(q_list) - 1):
            punto_destino_idx = idx + 2  # 1-based: despues de P1->P2, destino es P2

            self.mover_segmento(
                q_list[idx],
                q_list[idx + 1],
                garra_actual,
                f'P{idx + 1}',
                f'P{punto_destino_idx}',
                segment_time,
                rate_hz,
                segmento_idx=idx + 1,
            )

            # Si corresponde, abrir/cerrar al llegar al punto.
            garra_actual = self.ejecutar_evento_garra(
                punto_destino_idx,
                q_list[idx + 1],
                garra_actual,
                rate_hz,
            )

            # Pausa en puntos intermedios sin apagar publicaciones.
            if punto_destino_idx < len(q_list):
                self.publicar_durante(
                    q_list[idx + 1],
                    garra_actual,
                    hold_waypoint,
                    rate_hz,
                    f'P{punto_destino_idx} pausa',
                )

        self.publicar_durante(q_list[-1], garra_actual, hold_end, rate_hz, 'P9 final')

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
            self.get_logger().error('No se pudo calcular la trayectoria.')
            return

        self.get_logger().info('Resumen de los 9 puntos articulares:')
        for i, q in enumerate(q_list, start=1):
            evento = self.gripper_events.get(i, 'sin evento')
            self.get_logger().info(
                f'  P{i}: servos = {[round(s, 2) for s in q_to_servos(q)]} | evento: {evento}'
            )

        # Pausa para que robot_state_publisher/RViz se conecten.
        time.sleep(1.0)

        if loop_path:
            self.get_logger().info('loop_path=True: repitiendo trayectoria hasta Ctrl+C.')
            while rclpy.ok():
                self.ejecutar_una_vuelta(q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end)
        else:
            self.ejecutar_una_vuelta(q_list, rate_hz, segment_time, hold_start, hold_waypoint, hold_end)
            self.get_logger().info('Simulacion terminada.')


def main(args=None):
    rclpy.init(args=args)
    node = TrayectoriaNuevePuntosSim()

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
