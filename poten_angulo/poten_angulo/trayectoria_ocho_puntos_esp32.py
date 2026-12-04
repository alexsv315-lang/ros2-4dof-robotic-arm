#!/usr/bin/env python3
"""Nodo ROS 2: generación de trayectorias con SPLINE CÚBICO articular + IK.

Esta versión hace que ROS 2 domine el movimiento:
- ROS 2 define el tiempo entre waypoints.
- ROS 2 define la frecuencia de publicación.
- La ESP32 solo suaviza pequeñas discontinuidades entre referencias.

Idea principal:
- Primero se calcula IK solo para los puntos principales P1..P8.
- Luego se agrupan los puntos en bloques de movimiento.
- Cada bloque se interpola con spline cúbico global:
      q_j(t) = spline_cubico(t, q_j1, q_j2, ..., q_jN)
  para cada articulación j.
- El spline cúbico mantiene continuidad C2:
      posición continua, velocidad continua y aceleración continua.
- Cuando hay un evento de garra, el bloque se corta y el robot se detiene
  antes de abrir/cerrar la garra. Así la garra no actúa en pleno movimiento.
- La ESP32 recibe objetivos por /servo_angles.

Formato publicado en /servo_angles:
    [servo1, servo2, servo3, servo4, garra]

Recomendación:
- Usar trajectory_rate_hz de 10 a 15 Hz como punto inicial.
- Usar segment_time de 3 a 6 s si se desea un movimiento más lento.
- ServoEasing en la ESP32 debe usarse solo como suavizador extra, no como
  generador principal de trayectoria.

Modo de arranque:
- Si usar_postura_inicial_al_arrancar=True, el nodo ejecuta INICIO -> OPERACION.
- Si usar_postura_inicial_al_arrancar=False, el nodo asume que el robot ya quedó en OPERACION
  desde una ejecución anterior y empieza directamente desde OPERACION -> P1.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float32MultiArray

# Imports robustos: funcionan instalado con ros2 run y tambien ejecutando el archivo directo.
try:
    from poten_angulo.cinematica_directa import fk_from_q, rad_to_servo, servo_to_rad, FI, FI2
    from poten_angulo.restricciones import limitar_q, dentro_workspace, validar_solucion
except ImportError:
    from cinematica_directa import fk_from_q, rad_to_servo, servo_to_rad, FI, FI2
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
    max_iter: int = 260,
    pos_tol_cm: float = 0.35,
    phi_tol_deg: float = 5.0,
    damping: float = 0.06,
    alpha: float = 0.35,
    phi_weight: float = 6.0,
) -> Tuple[np.ndarray, float, float]:
    """
    IK por Damped Least Squares resolviendo posicion + orientacion.

    pose_d = [x_d, y_d, z_d, phi_d]
        x, y, z en cm
        phi en radianes
    """
    q = q0.copy().astype(float)
    phi_tol = np.deg2rad(phi_tol_deg)

    last_pos_err = 1e9
    last_phi_err = 1e9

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
# =========================================================
# Trayectoria compatible con ServoEasing
# =========================================================

def q_to_servos(q: np.ndarray) -> List[float]:
    """Convierte q del modelo DH a grados de servo modelo."""
    servos = [rad_to_servo(float(qi)) for qi in q]
    servos = np.clip(servos, 0.0, 180.0)
    return [float(s) for s in servos]


def servo_delta_max_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Diferencia maxima entre dos posturas expresada en grados de servo modelo."""
    s_a = np.array(q_to_servos(q_a), dtype=float)
    s_b = np.array(q_to_servos(q_b), dtype=float)
    return float(np.max(np.abs(s_b - s_a)))


def servo_base_delta_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Diferencia del servo 1/base entre dos posturas en grados de servo modelo."""
    s_a = np.array(q_to_servos(q_a), dtype=float)
    s_b = np.array(q_to_servos(q_b), dtype=float)
    return float(abs(s_b[0] - s_a[0]))


class TrayectoriaIKServoEasingESP32(Node):
    """Nodo de implementacion: IK en puntos principales + spline cúbico articular."""

    def __init__(self):
        super().__init__('trayectoria_ik_servoeasing_esp32')

        self.servo_pub = self.create_publisher(Float32MultiArray, 'servo_angles', 10)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)

        # Feedback desde ESP32. Se usa solo para confirmar comunicacion inicial.
        self.latest_pot_raw = [None, None, None, None]
        self.last_pot_msg_time = None
        self.pot_subs = [
            self.create_subscription(Float32, 'potentiometer1_value', lambda msg, i=0: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer2_value', lambda msg, i=1: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer3_value', lambda msg, i=2: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer4_value', lambda msg, i=3: self.pot_callback(msg, i), 10),
        ]

        # Postura inicial real del brazo en grados de SERVO MODELO.
        self.declare_parameter('init_servo1_deg', 90.0)
        self.declare_parameter('init_servo2_deg', 0.0)
        self.declare_parameter('init_servo3_deg', 180.0)
        self.declare_parameter('init_servo4_deg', 90.0)

        # Ocho puntos cartesianos en cm.
        self.declare_parameter('p1', [30.0, 0.0, 15.0])
        self.declare_parameter('p2', [35.0, 0.0, 15.0])
        self.declare_parameter('p3', [35.0, 0.0, 30.0])
        self.declare_parameter('p4', [0.0, -35.0, 30.0])
        self.declare_parameter('p5', [0.0, -35.0, 20.0])
        self.declare_parameter('p6', [0.0, -30.0, 20.0])
        self.declare_parameter('p7', [0.0, -30.0, 30.0])
        self.declare_parameter('p8', [30.0, 0.0, 30.0])

        # Punto de operacion. Por defecto P8.
        self.declare_parameter('operation_point_index', 8)

        # Modo de arranque:
        # - True: usa la postura mecanica inicial [90, 0, 180, 90] y genera INICIO -> OPERACION.
        # - False: asume que el brazo ya esta en OPERACION desde una ejecucion anterior
        #          y empieza directamente desde OPERACION -> P1.
        # Para pruebas repetidas se deja en False, asi no vuelve a la postura inicial.
        self.declare_parameter('usar_postura_inicial_al_arrancar', False)

        # Si se arranca desde OPERACION, publica unos instantes la referencia de operacion
        # para sincronizar la ESP32 antes de iniciar OPERACION -> P1.
        self.declare_parameter('sincronizar_operacion_al_arrancar', True)

        # Orientacion fija del efector final.
        self.declare_parameter('phi_efector_deg', -22.0)
        self.declare_parameter('phi_weight', 6.0)
        self.declare_parameter('pos_tol_cm', 0.35)
        self.declare_parameter('phi_tol_deg', 5.0)

        # Parametros de trayectoria.
        # ROS 2 debe dominar el movimiento: aquí se define el tiempo entre knots
        # del spline y la frecuencia de publicación.
        # La ESP32 solo hará un suavizado corto entre puntos.
        # Ejemplo: 3 s * 10 Hz + 1 = 31 puntos por segmento del spline.
        self.declare_parameter('segment_time', 3.0)
        self.declare_parameter('trajectory_rate_hz', 10.0)
        self.declare_parameter('min_publish_delta_deg', 0.05)
        self.declare_parameter('max_publish_delta_deg', 12.0)

        # Pausas.
        self.declare_parameter('hold_start', 1.0)
        self.declare_parameter('hold_waypoint', 0.20)
        self.declare_parameter('hold_operation', 0.5)
        self.declare_parameter('hold_end', 1.5)

        # Pausas de garra.
        # La idea es que el brazo se quede quieto antes, durante y despues
        # de abrir/cerrar la garra, para que la garra no actue en pleno movimiento.
        self.declare_parameter('gripper_pre_wait', 0.40)
        self.declare_parameter('gripper_open_wait', 1.50)
        self.declare_parameter('gripper_close_wait', 1.50)
        self.declare_parameter('gripper_post_wait', 0.40)

        # Se mantiene por compatibilidad si luego se lanza con este parametro antiguo.
        self.declare_parameter('gripper_wait', 1.50)
        self.declare_parameter('loop_path', False)

        # ESP32.
        self.declare_parameter('wait_for_esp32', True)
        self.declare_parameter('esp32_wait_timeout_sec', 15.0)
        self.declare_parameter('publish_joint_states', False)

        # Garra.
        self.declare_parameter('garra_abierta_deg', 90.0)
        self.declare_parameter('garra_cerrada_deg', 10.0)
        self.declare_parameter('garra_inicia_abierta', False)

        # Eventos de garra.
        # Indices 1-based: P1, P2, ..., P8.
        self.gripper_events_after: Dict[int, str] = {
            1: 'abrir',
            2: 'cerrar',
        }
        self.gripper_events_before: Dict[int, str] = {
            6: 'abrir',
        }

        # Ya no se usa modo híbrido: todos los tramos se mueven con
        # spline cúbico articular entre las soluciones IK principales.

        self.q_inicial = self.get_initial_q()
        self.last_q_published: Optional[np.ndarray] = None

        self.get_logger().info('Nodo listo: IK en puntos principales + spline cúbico articular.')
        self.get_logger().info('Secuencia: INICIO -> OPERACION -> P1 -> P2 -> ... -> P8/OPERACION.')
        self.get_logger().info('Los movimientos se agrupan en bloques y cada bloque usa spline cúbico global C2.')
        self.get_logger().info('ROS 2 domina la trayectoria; ServoEasing en ESP32 solo debe suavizar entre puntos.')
        self.get_logger().info('No se usa trayectoria cartesiana intermedia ni modo híbrido.')
        self.get_logger().info('Arranque por defecto: desde OPERACION. Si el brazo esta en INICIO, usar -p usar_postura_inicial_al_arrancar:=true')

    # =====================================================
    # Parametros y feedback
    # =====================================================

    def pot_callback(self, msg: Float32, idx: int):
        if 0 <= idx < 4:
            self.latest_pot_raw[idx] = float(msg.data)
            self.last_pot_msg_time = time.time()

    def esp32_feedback_ok(self) -> bool:
        return all(v is not None for v in self.latest_pot_raw)

    def wait_for_esp32_feedback(self) -> bool:
        timeout = float(self.get_parameter('esp32_wait_timeout_sec').value)
        t0 = time.time()
        self.get_logger().info('Esperando feedback inicial de ESP32 por topicos de potenciometros...')

        while rclpy.ok() and (time.time() - t0) < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.esp32_feedback_ok():
                self.get_logger().info(
                    'ESP32 detectada. RAW filtrados iniciales: '
                    f'{[round(v, 1) for v in self.latest_pot_raw]}'
                )
                return True

        faltantes = [i + 1 for i, v in enumerate(self.latest_pot_raw) if v is None]
        self.get_logger().error(
            f'No se recibio feedback completo de ESP32 en {timeout:.1f} s. '
            f'Potenciometros faltantes: {faltantes}'
        )
        return False

    def get_initial_servos(self) -> List[float]:
        return [
            float(self.get_parameter('init_servo1_deg').value),
            float(self.get_parameter('init_servo2_deg').value),
            float(self.get_parameter('init_servo3_deg').value),
            float(self.get_parameter('init_servo4_deg').value),
        ]

    def get_initial_q(self) -> np.ndarray:
        servos_ini = self.get_initial_servos()
        return np.array([servo_to_rad(s) for s in servos_ini], dtype=float)

    def get_waypoint_params(self) -> List[np.ndarray]:
        puntos = []
        for i in range(1, 9):
            p = np.array(self.get_parameter(f'p{i}').value, dtype=float)
            puntos.append(p)
        return puntos

    def get_operation_point_index(self) -> int:
        idx = int(self.get_parameter('operation_point_index').value)
        if idx < 1 or idx > 8:
            self.get_logger().warn(f'operation_point_index={idx} fuera de rango. Se usara P8.')
            idx = 8
        return idx

    def get_gripper_angles(self) -> Tuple[float, float]:
        abierta = float(self.get_parameter('garra_abierta_deg').value)
        cerrada = float(self.get_parameter('garra_cerrada_deg').value)
        return abierta, cerrada

    def initial_gripper(self) -> float:
        abierta, cerrada = self.get_gripper_angles()
        return abierta if bool(self.get_parameter('garra_inicia_abierta').value) else cerrada

    # =====================================================
    # Publicacion
    # =====================================================

    def publicar_estado(
        self,
        q: np.ndarray,
        garra_deg: float,
        etiqueta: Optional[str] = None,
        force: bool = False,
    ):
        """
        Publica una referencia hacia ESP32.

        Si force=False, evita publicar cambios demasiado pequenos. Esto reduce llamadas
        innecesarias a startEaseTo() en la ESP32.
        """
        min_delta = float(self.get_parameter('min_publish_delta_deg').value)

        if self.last_q_published is not None and not force:
            if servo_delta_max_deg(self.last_q_published, q) < min_delta:
                return

        if bool(self.get_parameter('publish_joint_states').value):
            joint_msg = JointState()
            joint_msg.header.stamp = self.get_clock().now().to_msg()
            joint_msg.name = ['joint1', 'joint2', 'joint3', 'joint4']
            joint_msg.position = [float(x) for x in q]
            self.joint_pub.publish(joint_msg)

        servos = q_to_servos(q)
        servo_msg = Float32MultiArray()
        servo_msg.data = servos + [float(garra_deg)]
        self.servo_pub.publish(servo_msg)
        self.last_q_published = q.copy()

        if etiqueta is not None:
            self.get_logger().info(
                f'{etiqueta} -> servos {[round(x, 1) for x in servos]}, garra {garra_deg:.1f} deg'
            )

    def publicar_durante(self, q: np.ndarray, garra_deg: float, duration: float, rate_hz: float, etiqueta: str):
        if duration <= 0.0:
            self.publicar_estado(q, garra_deg, etiqueta, force=True)
            return

        dt = 1.0 / max(rate_hz, 1.0)
        t0 = time.monotonic()
        next_time = t0
        first_log = True

        while rclpy.ok() and (time.monotonic() - t0) < duration:
            self.publicar_estado(q, garra_deg, etiqueta if first_log else None, force=first_log)
            first_log = False
            rclpy.spin_once(self, timeout_sec=0.0)

            next_time += dt
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    # =====================================================
    # IK
    # =====================================================

    def pose_d_from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        phi_efector_deg = float(self.get_parameter('phi_efector_deg').value)
        return np.array([xyz[0], xyz[1], xyz[2], np.deg2rad(phi_efector_deg)], dtype=float)

    def resolver_xyz(self, nombre: str, xyz, q0: np.ndarray, log: bool = True) -> Optional[np.ndarray]:
        xyz = np.array(xyz, dtype=float)

        if len(xyz) != 3:
            self.get_logger().error(f'{nombre} debe tener 3 valores [x, y, z]. Recibido: {xyz}')
            return None

        if not dentro_workspace(xyz):
            self.get_logger().error(f'{nombre} fuera del workspace: {xyz.tolist()} cm')
            return None

        phi_weight = float(self.get_parameter('phi_weight').value)
        pos_tol_cm = float(self.get_parameter('pos_tol_cm').value)
        phi_tol_deg = float(self.get_parameter('phi_tol_deg').value)

        q, pos_err_ik, phi_err_ik = ik_dls_pose(
            q0,
            self.pose_d_from_xyz(xyz),
            pos_tol_cm=pos_tol_cm,
            phi_tol_deg=phi_tol_deg,
            phi_weight=phi_weight,
        )
        q = limitar_q(q)

        if log:
            ok, error_pos = validar_solucion(xyz, fk_from_q, q, tol=2.5)
            xyz_final = fk_from_q(q)
            phi_final = phi_from_q(q)
            error_phi = wrap_to_pi(np.deg2rad(float(self.get_parameter('phi_efector_deg').value)) - phi_final)

            self.get_logger().info(f'{nombre} XYZ objetivo: {xyz.round(3).tolist()} cm')
            self.get_logger().info(f'{nombre} servos IK: {[round(s, 2) for s in q_to_servos(q)]}')
            self.get_logger().info(f'{nombre} XYZ FK: {xyz_final.round(3).tolist()} cm | error {error_pos:.3f} cm')
            self.get_logger().info(f'{nombre} orientacion: {np.rad2deg(phi_final):.2f} deg | error {np.rad2deg(error_phi):.2f} deg')

            if not ok:
                self.get_logger().warn(f'{nombre}: error de posicion mayor a 2.5 cm. Revisa punto/orientacion.')
        else:
            # Solo advertir si el punto intermedio sale muy mal.
            if pos_err_ik > 2.5:
                self.get_logger().warn(
                    f'{nombre}: IK intermedia con error aprox {pos_err_ik:.2f} cm y {phi_err_ik:.1f} deg'
                )

        return q

    def calcular_waypoints(self) -> Optional[List[np.ndarray]]:
        puntos = self.get_waypoint_params()
        q_list: List[np.ndarray] = []
        q_seed = self.q_inicial.copy()

        self.get_logger().info('Calculando IK de los 8 puntos principales...')
        for i, punto in enumerate(puntos, start=1):
            q = self.resolver_xyz(f'P{i}', punto, q_seed, log=True)
            if q is None:
                return None
            q_list.append(q)
            q_seed = q.copy()

        return q_list

    # =====================================================
    # Trayectoria con spline cúbico articular
    # =====================================================

    def generar_trayectoria_spline_cubico_articular(
        self,
        q_puntos: List[np.ndarray],
        segment_time: float,
        rate_hz: float,
    ) -> List[np.ndarray]:
        """
        Genera una trayectoria articular con spline cúbico global.

        Entrada:
            q_puntos = [q0, q1, q2, ..., qN]

        Para cada articulación se calcula un CubicSpline usando los tiempos:
            t = [0, segment_time, 2*segment_time, ...]

        Condición de borde:
            bc_type='clamped'
        Esto hace que la velocidad inicial y final del bloque sean cero.

        En los puntos internos, el spline cúbico garantiza continuidad C2:
            - posición continua
            - velocidad continua
            - aceleración continua

        Nota:
            Para que el spline realmente sea global, este método debe recibir
            3 o más puntos. Si recibe solo 2 puntos, funciona como un tramo
            cúbico punto a punto con velocidad cero en los extremos.
        """
        if len(q_puntos) < 2:
            return [limitar_q(q_puntos[0].copy())] if q_puntos else []

        q_mat = np.vstack([np.array(q, dtype=float) for q in q_puntos])
        n_puntos = q_mat.shape[0]

        # Tiempo de cada knot/waypoint.
        t_knots = np.array([i * segment_time for i in range(n_puntos)], dtype=float)
        total_time = float(t_knots[-1])

        # Muestras por segmento. Se construye así para asegurar que los knots
        # internos caigan exactamente en alguna muestra publicada.
        muestras_por_segmento = max(1, int(round(segment_time * rate_hz)))
        t_samples: List[float] = []
        for i in range(n_puntos - 1):
            t0 = t_knots[i]
            t1 = t_knots[i + 1]
            for k in range(muestras_por_segmento):
                alpha = k / muestras_por_segmento
                t_samples.append(float(t0 + alpha * (t1 - t0)))
        t_samples.append(total_time)
        t_samples_np = np.array(t_samples, dtype=float)

        # Un spline para las 4 articulaciones a la vez. axis=0 indica que
        # las filas son los tiempos y las columnas son las articulaciones.
        spline = CubicSpline(t_knots, q_mat, axis=0, bc_type='clamped')
        q_samples = spline(t_samples_np)

        muestras = [limitar_q(np.array(q, dtype=float)) for q in q_samples]

        # Aviso si alguna muestra tuvo que ser limitada por restricciones articulares.
        max_clip = float(np.max(np.abs(q_samples - np.vstack(muestras))))
        if max_clip > 1e-6:
            self.get_logger().warn(
                f'El spline generó valores fuera de límites articulares. '
                f'Se aplicó limitar_q(). max_clip={np.rad2deg(max_clip):.3f} deg'
            )

        return muestras

    def mover_spline_articular(
        self,
        q_puntos: List[np.ndarray],
        nombres: List[str],
        garra_deg: float,
        segment_time: float,
        rate_hz: float,
    ) -> np.ndarray:
        """
        Publica un bloque de movimiento usando spline cúbico articular.

        Ejemplo:
            q_puntos = [P2, P3, P4, P5]
            nombres  = ['P2', 'P3', 'P4', 'P5']

        El robot pasa por todos esos puntos sin detenerse en los puntos internos.
        Solo se detiene al inicio y al final del bloque.
        """
        if len(q_puntos) == 0:
            return np.zeros(4, dtype=float)

        if len(q_puntos) == 1:
            self.publicar_estado(q_puntos[0], garra_deg, f'{nombres[0]} mantenido', force=True)
            return q_puntos[0].copy()

        dt = 1.0 / rate_hz
        nombre = '->'.join(nombres)
        muestras = self.generar_trayectoria_spline_cubico_articular(q_puntos, segment_time, rate_hz)

        q_ini = q_puntos[0]
        q_fin = q_puntos[-1]
        delta_total = servo_delta_max_deg(q_ini, q_fin)
        delta_base = servo_base_delta_deg(q_ini, q_fin)
        total_time = segment_time * (len(q_puntos) - 1)

        self.get_logger().info(
            f'Bloque {nombre}: SPLINE CUBICO ARTICULAR | '
            f'{len(q_puntos)} knots | {len(muestras)} objetivos a {rate_hz:.1f} Hz | '
            f'total_time={total_time:.2f}s | delta_ini_fin={delta_total:.1f} deg | '
            f'delta_base_ini_fin={delta_base:.1f} deg | garra {garra_deg:.1f} deg'
        )

        next_time = time.monotonic()
        for k, q in enumerate(muestras, start=1):
            if not rclpy.ok():
                break

            etiqueta = None
            if k == 1 or k == len(muestras):
                etiqueta = f'{nombre} muestra {k}/{len(muestras)}'

            self.publicar_estado(q, garra_deg, etiqueta=etiqueta, force=(k == 1 or k == len(muestras)))
            rclpy.spin_once(self, timeout_sec=0.0)

            next_time += dt
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0.0:
                time.sleep(sleep_time)

        self.publicar_estado(q_fin, garra_deg, f'{nombres[-1]} alcanzado', force=True)
        return q_fin.copy()

    def ejecutar_bloque_si_corresponde(
        self,
        q_bloque: List[np.ndarray],
        nombres_bloque: List[str],
        garra_actual: float,
        segment_time: float,
        rate_hz: float,
    ) -> Tuple[np.ndarray, List[np.ndarray], List[str]]:
        """
        Ejecuta el bloque acumulado si tiene al menos dos puntos.

        Retorna:
            q_actual, nuevo_bloque_q, nuevo_bloque_nombres

        Luego de ejecutar, el nuevo bloque empieza en el último punto alcanzado.
        """
        if len(q_bloque) >= 2:
            q_actual = self.mover_spline_articular(
                q_bloque,
                nombres_bloque,
                garra_actual,
                segment_time,
                rate_hz,
            )
            return q_actual, [q_actual.copy()], [nombres_bloque[-1]]

        if len(q_bloque) == 1:
            return q_bloque[0].copy(), q_bloque, nombres_bloque

        return np.zeros(4, dtype=float), [], []
    # =====================================================
    # Eventos de garra
    # =====================================================

    def ejecutar_evento_garra_accion(
        self,
        accion: Optional[str],
        q_actual: np.ndarray,
        garra_actual: float,
        rate_hz: float,
        etiqueta_evento: str,
    ) -> float:
        """
        Ejecuta un evento de garra sin mover el brazo.

        Secuencia:
        1) Mantiene la postura actual con la garra en su estado anterior.
        2) Ordena abrir/cerrar la garra y mantiene la misma postura.
        3) Espera un tiempo extra de asentamiento antes de seguir la trayectoria.

        Esto evita que la garra abra/cierre mientras el brazo ya esta entrando al
        siguiente tramo de movimiento.
        """
        if accion is None:
            return garra_actual

        abierta, cerrada = self.get_gripper_angles()

        pre_wait = float(self.get_parameter('gripper_pre_wait').value)
        post_wait = float(self.get_parameter('gripper_post_wait').value)
        fallback_wait = float(self.get_parameter('gripper_wait').value)

        if accion == 'cerrar':
            nueva_garra = cerrada
            espera_accion = float(self.get_parameter('gripper_close_wait').value)
            self.get_logger().info(
                f'{etiqueta_evento}: CERRAR garra | '
                f'pre={pre_wait:.2f}s, accion={espera_accion:.2f}s, post={post_wait:.2f}s'
            )
        elif accion == 'abrir':
            nueva_garra = abierta
            espera_accion = float(self.get_parameter('gripper_open_wait').value)
            self.get_logger().info(
                f'{etiqueta_evento}: ABRIR garra | '
                f'pre={pre_wait:.2f}s, accion={espera_accion:.2f}s, post={post_wait:.2f}s'
            )
        else:
            self.get_logger().warn(f'{etiqueta_evento}: evento de garra no reconocido: {accion}')
            return garra_actual

        # Seguridad: si algun parametro nuevo se pone en cero por error,
        # se usa gripper_wait como tiempo minimo de accion.
        if espera_accion <= 0.0:
            espera_accion = fallback_wait

        # 1) Espera corta para que el brazo termine de asentarse antes de accionar la garra.
        if pre_wait > 0.0:
            self.publicar_durante(
                q_actual,
                garra_actual,
                pre_wait,
                rate_hz,
                f'{etiqueta_evento}: pausa antes de accionar garra',
            )

        # 2) Acciona la garra manteniendo la misma postura articular.
        self.publicar_durante(
            q_actual,
            nueva_garra,
            espera_accion,
            rate_hz,
            f'{etiqueta_evento}: ejecutando {accion} garra',
        )

        # 3) Espera de asentamiento antes de iniciar el siguiente movimiento.
        if post_wait > 0.0:
            self.publicar_durante(
                q_actual,
                nueva_garra,
                post_wait,
                rate_hz,
                f'{etiqueta_evento}: pausa despues de accionar garra',
            )

        return nueva_garra

    def evento_despues_de_llegar(self, punto_idx: int, q_actual: np.ndarray, garra_actual: float, rate_hz: float) -> float:
        return self.ejecutar_evento_garra_accion(
            self.gripper_events_after.get(punto_idx),
            q_actual,
            garra_actual,
            rate_hz,
            f'Evento al llegar a P{punto_idx}',
        )

    def evento_antes_de_ir(self, punto_destino_idx: int, q_actual: np.ndarray, garra_actual: float, rate_hz: float) -> float:
        return self.ejecutar_evento_garra_accion(
            self.gripper_events_before.get(punto_destino_idx),
            q_actual,
            garra_actual,
            rate_hz,
            f'Evento antes de ir a P{punto_destino_idx}',
        )

    # =====================================================
    # Ejecucion completa
    # =====================================================

    def ejecutar_una_vuelta(
        self,
        q_list: List[np.ndarray],
        q_operacion: np.ndarray,
        operation_point_index: int,
        puntos: List[np.ndarray],
        rate_hz: float,
        segment_time: float,
        hold_start: float,
        hold_waypoint: float,
        hold_operation: float,
        hold_end: float,
        hacer_inicio: bool = True,
    ):
        """
        Ejecuta una vuelta usando spline cúbico articular.

        Estrategia:
        - Se calcula IK solo para los puntos principales.
        - Se arma la secuencia OPERACION -> P1 -> P2 -> ... -> P8.
        - Los puntos se agrupan en bloques spline.
        - El bloque se corta cuando hay un evento de garra, porque ahí sí se
          necesita que el robot se detenga antes/durante/después de abrir/cerrar.

        Ejemplo con los eventos configurados:
            OPERACION -> P1        se detiene y abre garra
            P1 -> P2               se detiene y cierra garra
            P2 -> P3 -> P4 -> P5   spline cúbico global sin detenerse en P3/P4
            P5                     se detiene y abre garra antes de ir a P6
            P5 -> P6 -> P7 -> P8   spline cúbico global sin detenerse en P6/P7
        """
        garra_actual = self.initial_gripper()
        nombre_operacion = f'OPERACION(P{operation_point_index})'

        # Si no se ejecuta el inicio, se asume que el brazo ya está en operación.
        q_actual = q_operacion.copy()

        if hacer_inicio:
            # Publica la postura inicial real para sincronizar referencia.
            self.publicar_durante(
                self.q_inicial,
                garra_actual,
                hold_start,
                rate_hz,
                'INICIO servos [90, 0, 180, 90]',
            )

            # INICIO -> OPERACION. Es un bloque de 2 puntos; se usa spline cúbico
            # con velocidad inicial/final cero.
            q_actual = self.mover_spline_articular(
                [self.q_inicial, q_operacion],
                ['INICIO', nombre_operacion],
                garra_actual,
                segment_time,
                rate_hz,
            )

            self.publicar_durante(
                q_actual,
                garra_actual,
                hold_operation,
                rate_hz,
                f'{nombre_operacion} pausa inicial',
            )
        else:
            # Arranque para ejecuciones repetidas:
            # se asume que el brazo ya quedo en OPERACION al finalizar la ejecucion anterior.
            # No se manda la postura INICIO, por lo tanto no regresa a [90, 0, 180, 90].
            q_actual = q_operacion.copy()
            if bool(self.get_parameter('sincronizar_operacion_al_arrancar').value):
                self.get_logger().info(
                    f'Arranque desde {nombre_operacion}: se omite INICIO y se sincroniza la referencia actual.'
                )
                self.publicar_durante(
                    q_actual,
                    garra_actual,
                    hold_operation,
                    rate_hz,
                    f'{nombre_operacion} sincronizacion inicial',
                )
            else:
                self.get_logger().info(f'Arranque desde {nombre_operacion}: se omite INICIO sin pausa de sincronizacion.')

        # Secuencia principal: OPERACION -> P1 -> P2 -> ... -> P8.
        secuencia: List[Tuple[str, Optional[int], np.ndarray]] = [(nombre_operacion, None, q_actual.copy())]
        for i, q in enumerate(q_list, start=1):
            secuencia.append((f'P{i}', i, q.copy()))

        # Bloque acumulado para el spline global.
        q_bloque: List[np.ndarray] = [secuencia[0][2].copy()]
        nombres_bloque: List[str] = [secuencia[0][0]]

        # Recorre cada destino. Los eventos de garra cortan el spline para que
        # el brazo se detenga donde corresponde.
        for nombre_destino, idx_destino, q_destino in secuencia[1:]:

            # Si hay evento ANTES de ir al destino, primero ejecuta el bloque
            # hasta el punto actual, luego acciona garra detenido.
            if idx_destino is not None and idx_destino in self.gripper_events_before:
                q_actual, q_bloque, nombres_bloque = self.ejecutar_bloque_si_corresponde(
                    q_bloque,
                    nombres_bloque,
                    garra_actual,
                    segment_time,
                    rate_hz,
                )

                garra_actual = self.evento_antes_de_ir(idx_destino, q_actual, garra_actual, rate_hz)

                if hold_waypoint > 0.0:
                    self.publicar_durante(
                        q_actual,
                        garra_actual,
                        hold_waypoint,
                        rate_hz,
                        f'{nombres_bloque[-1]} pausa por evento antes de P{idx_destino}',
                    )

            # Agrega el destino al bloque actual.
            q_bloque.append(q_destino.copy())
            nombres_bloque.append(nombre_destino)

            # Si hay evento DESPUES de llegar al destino, ejecuta el bloque
            # incluyendo ese destino, luego acciona garra detenido.
            if idx_destino is not None and idx_destino in self.gripper_events_after:
                q_actual, q_bloque, nombres_bloque = self.ejecutar_bloque_si_corresponde(
                    q_bloque,
                    nombres_bloque,
                    garra_actual,
                    segment_time,
                    rate_hz,
                )

                garra_actual = self.evento_despues_de_llegar(idx_destino, q_actual, garra_actual, rate_hz)

                if hold_waypoint > 0.0:
                    self.publicar_durante(
                        q_actual,
                        garra_actual,
                        hold_waypoint,
                        rate_hz,
                        f'P{idx_destino} pausa por evento al llegar',
                    )

        # Ejecuta el último bloque pendiente, por ejemplo P5 -> P6 -> P7 -> P8.
        q_actual, q_bloque, nombres_bloque = self.ejecutar_bloque_si_corresponde(
            q_bloque,
            nombres_bloque,
            garra_actual,
            segment_time,
            rate_hz,
        )

        # Si P8 no es el punto de operación, vuelve a operación con spline cúbico.
        if operation_point_index != 8:
            q_actual = self.mover_spline_articular(
                [q_actual, q_operacion],
                ['P8', nombre_operacion],
                garra_actual,
                segment_time,
                rate_hz,
            )
            self.publicar_durante(q_actual, garra_actual, hold_end, rate_hz, f'{nombre_operacion} final')
        else:
            self.publicar_durante(q_actual, garra_actual, hold_end, rate_hz, 'P8/OPERACION final')

    def ejecutar(self):
        rate_hz = float(self.get_parameter('trajectory_rate_hz').value)
        segment_time = float(self.get_parameter('segment_time').value)
        hold_start = float(self.get_parameter('hold_start').value)
        hold_waypoint = float(self.get_parameter('hold_waypoint').value)
        hold_operation = float(self.get_parameter('hold_operation').value)
        hold_end = float(self.get_parameter('hold_end').value)
        loop_path = bool(self.get_parameter('loop_path').value)
        operation_point_index = self.get_operation_point_index()
        usar_postura_inicial = bool(self.get_parameter('usar_postura_inicial_al_arrancar').value)
        sincronizar_operacion = bool(self.get_parameter('sincronizar_operacion_al_arrancar').value)

        if rate_hz <= 0.0:
            self.get_logger().error('trajectory_rate_hz debe ser mayor que cero.')
            return
        if segment_time <= 0.0:
            self.get_logger().error('segment_time debe ser mayor que cero.')
            return

        puntos = self.get_waypoint_params()
        q_list = self.calcular_waypoints()
        if q_list is None:
            self.get_logger().error('No se pudo calcular IK de los puntos principales.')
            return

        q_operacion = q_list[operation_point_index - 1]

        self.get_logger().info('Resumen de objetivos principales:')
        if usar_postura_inicial:
            self.get_logger().info(f'  ARRANQUE: INICIO -> OPERACION')
            self.get_logger().info(f'  INICIO: servos = {[round(s, 2) for s in q_to_servos(self.q_inicial)]}')
        else:
            self.get_logger().info(
                f'  ARRANQUE: desde OPERACION(P{operation_point_index}); no se enviara la postura INICIO. '
                f'sincronizar_operacion={sincronizar_operacion}'
            )
        self.get_logger().info(
            f'  OPERACION(P{operation_point_index}): servos = {[round(s, 2) for s in q_to_servos(q_operacion)]}'
        )
        for i, q in enumerate(q_list, start=1):
            eventos = []
            if i in self.gripper_events_before:
                eventos.append(f'antes: {self.gripper_events_before[i]}')
            if i in self.gripper_events_after:
                eventos.append(f'al llegar: {self.gripper_events_after[i]}')
            evento_txt = ', '.join(eventos) if eventos else 'sin evento'
            self.get_logger().info(f'  P{i}: servos = {[round(s, 2) for s in q_to_servos(q)]} | evento: {evento_txt}')

        self.get_logger().info(
            f'Trayectoria configurada: segment_time={segment_time:.2f}s, '
            f'trajectory_rate_hz={rate_hz:.2f}Hz. '
            'Generación: spline cúbico articular entre puntos IK principales. '
            'ROS 2 domina tiempo y puntos; ESP32 solo suaviza.'
        )

        if bool(self.get_parameter('wait_for_esp32').value):
            if not self.wait_for_esp32_feedback():
                self.get_logger().error('Ejecucion cancelada para evitar movimiento sin comunicacion inicial con ESP32.')
                return
        else:
            self.get_logger().warn('wait_for_esp32=False: se ejecutara sin confirmar feedback inicial de ESP32.')

        time.sleep(1.0)

        if loop_path:
            primera_vuelta = usar_postura_inicial
            while rclpy.ok():
                self.ejecutar_una_vuelta(
                    q_list,
                    q_operacion,
                    operation_point_index,
                    puntos,
                    rate_hz,
                    segment_time,
                    hold_start,
                    hold_waypoint,
                    hold_operation,
                    hold_end,
                    hacer_inicio=primera_vuelta,
                )
                primera_vuelta = False
        else:
            self.ejecutar_una_vuelta(
                q_list,
                q_operacion,
                operation_point_index,
                puntos,
                rate_hz,
                segment_time,
                hold_start,
                hold_waypoint,
                hold_operation,
                hold_end,
                hacer_inicio=usar_postura_inicial,
            )
            self.get_logger().info('Trayectoria terminada. El brazo queda en OPERACION/P8.')


def main(args=None):
    rclpy.init(args=args)
    node = TrayectoriaIKServoEasingESP32()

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
