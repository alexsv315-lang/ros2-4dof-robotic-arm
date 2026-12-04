#!/usr/bin/env python3
"""
Nodo de prueba: trayectoria entre DOS puntos cartesianos usando IK solo de posicion,
adaptado para ESP32 + micro-ROS.

Version con diagnostico especial para SERVO 3.

Objetivo:
- Mantener la generacion quintica.
- Suavizar especialmente el servo 3.
- Permitir congelar el servo 3 para diferenciar si el problema viene de:
  1) trayectoria / codigo ROS 2,
  2) PID / feedback en ESP32,
  3) electronica / alimentacion / servo fisico.

Publica:
/servo_angles -> [servo1, servo2, servo3, servo4, garra]
"""

import time
from typing import List, Optional, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float32MultiArray

try:
    from poten_angulo.cinematica_directa import fk_from_q, rad_to_servo, servo_to_rad
    from poten_angulo.restricciones import limitar_q, dentro_workspace, validar_solucion
except ImportError:
    from cinematica_directa import fk_from_q, rad_to_servo, servo_to_rad
    from restricciones import limitar_q, dentro_workspace, validar_solucion


# =========================================================
# Utilidades generales
# =========================================================

def clamp_value(x: float, xmin: float, xmax: float) -> float:
    return max(xmin, min(xmax, x))


def clamp_servos(servos: np.ndarray) -> np.ndarray:
    return np.clip(np.array(servos, dtype=float), 0.0, 180.0)


def q_to_servos(q: np.ndarray) -> List[float]:
    """
    Convierte q del modelo DH a grados de servo modelo.
    """
    servos = [rad_to_servo(float(qi)) for qi in q]
    servos = clamp_servos(servos)
    return [float(s) for s in servos]


def servos_to_q(servos: List[float]) -> np.ndarray:
    """
    Convierte grados de servo modelo a q del modelo DH.
    """
    servos = clamp_servos(np.array(servos, dtype=float))
    return np.array([servo_to_rad(float(s)) for s in servos], dtype=float)


def s_quintica_tau(tau: float) -> float:
    """
    Escalamiento quintico normalizado.
    tau va de 0 a 1.
    Velocidad y aceleracion cero al inicio y al final.
    """
    tau = clamp_value(float(tau), 0.0, 1.0)
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


# =========================================================
# IK Damped Least Squares solo con posicion XYZ
# =========================================================

def numerical_jacobian_position(q: np.ndarray, delta: float = 1e-6) -> np.ndarray:
    """
    Jacobiano numerico solo para posicion [x, y, z].
    Resultado: matriz 3 x 4.
    """
    n = len(q)
    J = np.zeros((3, n))
    pos0 = np.array(fk_from_q(q), dtype=float)

    for i in range(n):
        q_delta = q.copy()
        q_delta[i] += delta

        pos1 = np.array(fk_from_q(q_delta), dtype=float)
        diff = pos1 - pos0

        J[:, i] = diff / delta

    return J


def ik_dls_position(
    q0: np.ndarray,
    pos_d: np.ndarray,
    max_iter: int = 700,
    pos_tol_cm: float = 0.30,
    damping: float = 0.06,
    alpha: float = 0.28,
    q_prefer: Optional[np.ndarray] = None,
    null_gain: float = 0.04,
    max_step_rad: float = 0.22,
) -> Tuple[np.ndarray, float]:
    """
    IK por Damped Least Squares resolviendo solo posicion.

    Mejora:
    - Usa regularizacion en el espacio nulo.
    - Esto intenta mantener la nueva solucion cerca de q_prefer.
    - Ayuda a evitar que una articulacion libre, como el servo 4,
      cambie de forma innecesaria entre soluciones.
    """
    q = q0.copy().astype(float)

    if q_prefer is None:
        q_prefer = q0.copy().astype(float)
    else:
        q_prefer = q_prefer.copy().astype(float)

    last_pos_err = None

    for _ in range(max_iter):
        pos_actual = np.array(fk_from_q(q), dtype=float)
        e = pos_d - pos_actual

        pos_err = np.linalg.norm(e)
        last_pos_err = pos_err

        if pos_err < pos_tol_cm:
            break

        J = numerical_jacobian_position(q)

        JT = J.T
        JJt = J @ JT

        lambda_val = damping * (1.0 + np.linalg.norm(e))

        J_dls = JT @ np.linalg.solve(
            JJt + (lambda_val ** 2) * np.eye(3),
            np.eye(3),
        )

        dq_task = J_dls @ e

        # Regularizacion en espacio nulo.
        N = np.eye(len(q)) - J_dls @ J
        dq_null = null_gain * (q_prefer - q)

        dq = dq_task + N @ dq_null

        dq_norm = np.linalg.norm(dq)
        if dq_norm > max_step_rad:
            dq = dq / dq_norm * max_step_rad

        q = q + alpha * dq
        q = limitar_q(q)

        if np.linalg.norm(dq) < 1e-7:
            break

    return limitar_q(q), float(last_pos_err)


# =========================================================
# Nodo principal
# =========================================================

class TrayectoriaDosPuntosServo3Debug(Node):
    def __init__(self):
        super().__init__('trayectoria_dos_puntos_servo3_debug')

        self.servo_pub = self.create_publisher(Float32MultiArray, 'servo_angles', 10)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)

        # Topic auxiliar:
        # [segmento, muestra, total_muestras, servo1, servo2, servo3, servo4, garra]
        self.debug_pub = self.create_publisher(Float32MultiArray, 'trayectoria_debug', 10)

        # Feedback desde ESP32.
        self.latest_pot_raw = [None, None, None, None]
        self.last_pot_msg_time = None

        self.pot_subs = [
            self.create_subscription(Float32, 'potentiometer1_value', lambda msg, i=0: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer2_value', lambda msg, i=1: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer3_value', lambda msg, i=2: self.pot_callback(msg, i), 10),
            self.create_subscription(Float32, 'potentiometer4_value', lambda msg, i=3: self.pot_callback(msg, i), 10),
        ]

        # =====================================================
        # Parametros de postura inicial
        # =====================================================
        self.declare_parameter('init_servo1_deg', 90.0)
        self.declare_parameter('init_servo2_deg', 0.0)
        self.declare_parameter('init_servo3_deg', 180.0)
        self.declare_parameter('init_servo4_deg', 90.0)

        # =====================================================
        # Puntos cartesianos en cm
        # =====================================================
        self.declare_parameter('p1', [30.0, 0.0, 15.0])
        self.declare_parameter('p2', [30.0, 0.0, 25.0])

        # =====================================================
        # Parametros de IK
        # =====================================================
        self.declare_parameter('pos_tol_cm', 0.30)
        self.declare_parameter('ik_damping', 0.06)
        self.declare_parameter('ik_alpha', 0.28)
        self.declare_parameter('ik_null_gain', 0.04)
        self.declare_parameter('ik_max_step_rad', 0.22)

        # =====================================================
        # Parametros temporales de trayectoria
        # =====================================================
        self.declare_parameter('segment_time', 5.0)
        self.declare_parameter('rate_hz', 25.0)

        # Limites generales para los servos.
        self.declare_parameter('max_delta_servo_deg', 0.6)
        self.declare_parameter('max_servo_speed_deg_s', 35.0)

        # Evita publicar cambios demasiado pequenos.
        self.declare_parameter('min_publish_delta_deg', 0.08)

        # =====================================================
        # Tratamiento especial para SERVO 3
        # =====================================================
        self.declare_parameter('servo3_special_filter', True)

        # Congela el servo 3 para diagnostico.
        self.declare_parameter('servo3_freeze', False)
        self.declare_parameter('servo3_fixed_deg', 180.0)

        # Limites especiales del servo 3.
        self.declare_parameter('servo3_max_delta_deg', 0.25)
        self.declare_parameter('servo3_max_speed_deg_s', 15.0)

        # Filtro extra para servo 3.
        # 0.0 = casi no cambia; 1.0 = sin filtro.
        self.declare_parameter('servo3_filter_alpha', 0.35)

        # Muestra por consola lo que se envia al servo 3.
        self.declare_parameter('servo3_debug', True)

        self.last_servo3_cmd = None

        # =====================================================
        # Secuencia
        # =====================================================
        self.declare_parameter('usar_postura_inicial_al_arrancar', True)

        self.declare_parameter('hold_start', 1.0)
        self.declare_parameter('hold_p1', 0.5)
        self.declare_parameter('hold_p2', 1.5)
        self.declare_parameter('hold_publish_hz', 5.0)

        # Logs/debug.
        self.declare_parameter('log_intermediate_points', False)
        self.declare_parameter('log_every_n_samples', 15)
        self.declare_parameter('publish_debug', False)
        self.declare_parameter('publish_joint_states', False)

        # ESP32.
        self.declare_parameter('wait_for_esp32', True)
        self.declare_parameter('esp32_wait_timeout_sec', 15.0)

        # Garra.
        self.declare_parameter('garra_abierta_deg', 90.0)
        self.declare_parameter('garra_cerrada_deg', 10.0)
        self.declare_parameter('garra_inicia_abierta', False)

        # Para diagnostico puedes poner mantener.
        self.declare_parameter('evento_p1', 'mantener')
        self.declare_parameter('evento_p2', 'mantener')
        self.declare_parameter('gripper_wait', 0.5)

        self.q_inicial = self.get_initial_q()
        self.q_seed = self.q_inicial.copy()

        self.get_logger().info('Nodo listo: trayectoria de DOS puntos con diagnostico del SERVO 3.')
        self.get_logger().info('Modo IK: solo posicion XYZ.')
        self.get_logger().info('Trayectoria: quintica en grados de servo.')
        self.get_logger().info('Publica /servo_angles con [servo1, servo2, servo3, servo4, garra].')

    # =====================================================
    # Feedback ESP32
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

        self.get_logger().info(
            'Esperando feedback de ESP32 en /potentiometer1_value ... /potentiometer4_value'
        )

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
            f'Potenciometros faltantes: {faltantes}.'
        )
        return False

    # =====================================================
    # Conversiones
    # =====================================================

    def get_initial_servos(self) -> List[float]:
        return [
            float(self.get_parameter('init_servo1_deg').value),
            float(self.get_parameter('init_servo2_deg').value),
            float(self.get_parameter('init_servo3_deg').value),
            float(self.get_parameter('init_servo4_deg').value),
        ]

    def get_initial_q(self) -> np.ndarray:
        return servos_to_q(self.get_initial_servos())

    def get_gripper_angles(self):
        abierta = float(self.get_parameter('garra_abierta_deg').value)
        cerrada = float(self.get_parameter('garra_cerrada_deg').value)
        return abierta, cerrada

    def initial_gripper(self) -> float:
        abierta, cerrada = self.get_gripper_angles()
        if bool(self.get_parameter('garra_inicia_abierta').value):
            return abierta
        return cerrada

    # =====================================================
    # Filtro especial para servo 3
    # =====================================================

    def aplicar_filtro_servo3(self, servos: List[float]) -> List[float]:
        """
        Aplica tratamiento especial al servo 3.

        servo3 corresponde al indice 2 dentro de:
        [servo1, servo2, servo3, servo4]
        """
        servos = [float(x) for x in servos]
        servo3_idx = 2

        # Modo diagnostico:
        # El servo 3 recibe siempre un angulo fijo.
        if bool(self.get_parameter('servo3_freeze').value):
            fixed = float(self.get_parameter('servo3_fixed_deg').value)
            fixed = clamp_value(fixed, 0.0, 180.0)
            servos[servo3_idx] = fixed
            self.last_servo3_cmd = fixed
            return servos

        # Si el filtro esta apagado, envia el valor normal.
        if not bool(self.get_parameter('servo3_special_filter').value):
            self.last_servo3_cmd = servos[servo3_idx]
            return servos

        alpha = float(self.get_parameter('servo3_filter_alpha').value)
        alpha = clamp_value(alpha, 0.01, 1.0)

        original = clamp_value(servos[servo3_idx], 0.0, 180.0)

        if self.last_servo3_cmd is None:
            self.last_servo3_cmd = original
            servos[servo3_idx] = original
            return servos

        # Filtro pasa-bajo solo para servo 3.
        filtered = self.last_servo3_cmd + alpha * (original - self.last_servo3_cmd)

        # Limitador de cambio por publicacion solo para servo 3.
        max_delta = float(self.get_parameter('servo3_max_delta_deg').value)
        max_delta = max(0.01, max_delta)

        delta = filtered - self.last_servo3_cmd

        if abs(delta) > max_delta:
            if delta > 0:
                filtered = self.last_servo3_cmd + max_delta
            else:
                filtered = self.last_servo3_cmd - max_delta

        filtered = clamp_value(filtered, 0.0, 180.0)

        if bool(self.get_parameter('servo3_debug').value):
            if abs(filtered - self.last_servo3_cmd) > 0.05:
                self.get_logger().info(
                    f'SERVO3 debug | original={original:.2f} deg | '
                    f'filtrado={filtered:.2f} deg | '
                    f'delta={filtered - self.last_servo3_cmd:.2f} deg'
                )

        self.last_servo3_cmd = filtered
        servos[servo3_idx] = filtered

        return servos

    # =====================================================
    # Publicaciones
    # =====================================================

    def publicar_servos(
        self,
        servos: List[float],
        garra_deg: float,
        etiqueta: Optional[str] = None,
        segmento: Optional[int] = None,
        muestra: Optional[int] = None,
        total_muestras: Optional[int] = None,
    ):
        servos = [float(x) for x in clamp_servos(np.array(servos, dtype=float))]

        # Filtro / congelamiento especial del servo 3.
        servos = self.aplicar_filtro_servo3(servos)

        garra_deg = float(clamp_value(garra_deg, 0.0, 180.0))

        now = self.get_clock().now().to_msg()

        if bool(self.get_parameter('publish_joint_states').value):
            q = servos_to_q(servos)

            joint_msg = JointState()
            joint_msg.header.stamp = now
            joint_msg.name = ['joint1', 'joint2', 'joint3', 'joint4']
            joint_msg.position = [float(x) for x in q]
            self.joint_pub.publish(joint_msg)

        servo_msg = Float32MultiArray()
        servo_msg.data = servos + [garra_deg]
        self.servo_pub.publish(servo_msg)

        if (
            bool(self.get_parameter('publish_debug').value)
            and segmento is not None
            and muestra is not None
            and total_muestras is not None
        ):
            debug_msg = Float32MultiArray()
            debug_msg.data = [
                float(segmento),
                float(muestra),
                float(total_muestras),
                servos[0],
                servos[1],
                servos[2],
                servos[3],
                garra_deg,
            ]
            self.debug_pub.publish(debug_msg)

        if etiqueta is not None:
            self.get_logger().info(
                f'{etiqueta} -> servos {[round(x, 2) for x in servos]}, '
                f'garra {garra_deg:.1f} deg'
            )

    def publicar_q(
        self,
        q: np.ndarray,
        garra_deg: float,
        etiqueta: Optional[str] = None,
    ):
        self.publicar_servos(q_to_servos(q), garra_deg, etiqueta=etiqueta)

    def publicar_durante_servos(
        self,
        servos: List[float],
        garra_deg: float,
        duration: float,
        etiqueta: str,
    ):
        hold_hz = float(self.get_parameter('hold_publish_hz').value)
        hold_hz = max(1.0, hold_hz)

        if duration <= 0.0:
            self.publicar_servos(servos, garra_deg, etiqueta)
            return

        dt = 1.0 / hold_hz
        t0 = time.monotonic()
        next_time = t0
        first_log = True

        while rclpy.ok() and (time.monotonic() - t0) < duration:
            self.publicar_servos(servos, garra_deg, etiqueta if first_log else None)
            first_log = False

            rclpy.spin_once(self, timeout_sec=0.0)

            next_time += dt
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    def publicar_durante_q(
        self,
        q: np.ndarray,
        garra_deg: float,
        duration: float,
        etiqueta: str,
    ):
        self.publicar_durante_servos(q_to_servos(q), garra_deg, duration, etiqueta)

    # =====================================================
    # IK de puntos
    # =====================================================

    def resolver_punto(self, nombre: str, punto_xyz, q0: np.ndarray):
        punto_xyz = np.array(punto_xyz, dtype=float)

        if len(punto_xyz) != 3:
            self.get_logger().error(
                f'{nombre} debe tener 3 valores [x, y, z]. Recibido: {punto_xyz}'
            )
            return None

        if not dentro_workspace(punto_xyz):
            self.get_logger().error(
                f'{nombre} fuera del workspace: {punto_xyz.tolist()} cm. Movimiento cancelado.'
            )
            return None

        pos_tol_cm = float(self.get_parameter('pos_tol_cm').value)
        ik_damping = float(self.get_parameter('ik_damping').value)
        ik_alpha = float(self.get_parameter('ik_alpha').value)
        ik_null_gain = float(self.get_parameter('ik_null_gain').value)
        ik_max_step_rad = float(self.get_parameter('ik_max_step_rad').value)

        q, _ = ik_dls_position(
            q0=q0,
            pos_d=punto_xyz,
            pos_tol_cm=pos_tol_cm,
            damping=ik_damping,
            alpha=ik_alpha,
            q_prefer=q0,
            null_gain=ik_null_gain,
            max_step_rad=ik_max_step_rad,
        )

        q = limitar_q(q)

        ok, error_pos = validar_solucion(punto_xyz, fk_from_q, q, tol=2.5)
        servos = q_to_servos(q)
        xyz_final = np.array(fk_from_q(q), dtype=float)

        self.get_logger().info(f'{nombre} objetivo XYZ: {punto_xyz.round(3).tolist()} cm')
        self.get_logger().info(f'{nombre} servos IK: {[round(s, 2) for s in servos]}')
        self.get_logger().info(f'{nombre} XYZ FK: {xyz_final.round(3).tolist()} cm | error {error_pos:.3f} cm')

        if not ok:
            self.get_logger().warn(
                f'{nombre}: error de posicion mayor a 2.5 cm. '
                'Revisa el punto o cambia la semilla inicial.'
            )

        return q

    # =====================================================
    # Generacion quintica en grados de servo
    # =====================================================

    def calcular_tiempo_seguro(
        self,
        servos_ini: np.ndarray,
        servos_fin: np.ndarray,
        segment_time: float,
        rate_hz: float,
    ) -> float:
        """
        Calcula una duracion segura para que la trayectoria no mande saltos bruscos.

        Incluye limites generales y limites especiales para servo 3.
        """
        s_ini = np.array(servos_ini, dtype=float)
        s_fin = np.array(servos_fin, dtype=float)

        delta = np.abs(s_fin - s_ini)
        delta_max = float(np.max(delta))

        T = max(0.1, float(segment_time))

        max_speed = float(self.get_parameter('max_servo_speed_deg_s').value)
        max_delta = float(self.get_parameter('max_delta_servo_deg').value)

        # Para una quintica minimum jerk:
        # velocidad pico aproximada = 1.875 * delta / T
        if max_speed > 0.0 and delta_max > 0.0:
            T_speed = 1.875 * delta_max / max_speed
            T = max(T, T_speed)

        if max_delta > 0.0 and rate_hz > 0.0 and delta_max > 0.0:
            muestras_min = int(np.ceil(delta_max / max_delta)) + 1
            T_delta = (muestras_min - 1) / rate_hz
            T = max(T, T_delta)

        # Restriccion especial para servo 3.
        servo3_delta = float(delta[2])

        servo3_speed = float(self.get_parameter('servo3_max_speed_deg_s').value)
        servo3_max_delta = float(self.get_parameter('servo3_max_delta_deg').value)

        if servo3_speed > 0.0 and servo3_delta > 0.0:
            T_servo3_speed = 1.875 * servo3_delta / servo3_speed
            T = max(T, T_servo3_speed)

        if servo3_max_delta > 0.0 and rate_hz > 0.0 and servo3_delta > 0.0:
            muestras_min_servo3 = int(np.ceil(servo3_delta / servo3_max_delta)) + 1
            T_servo3_delta = (muestras_min_servo3 - 1) / rate_hz
            T = max(T, T_servo3_delta)

        return T

    def generar_servos_intermedios(
        self,
        servos_ini: List[float],
        servos_fin: List[float],
        segment_time: float,
        rate_hz: float,
    ) -> Tuple[List[List[float]], float]:
        """
        Genera trayectoria quintica directamente en grados de servo.
        """
        s_ini = clamp_servos(np.array(servos_ini, dtype=float))
        s_fin = clamp_servos(np.array(servos_fin, dtype=float))

        T_real = self.calcular_tiempo_seguro(s_ini, s_fin, segment_time, rate_hz)

        total_muestras = max(2, int(round(T_real * rate_hz)) + 1)

        muestras: List[List[float]] = []

        for k in range(total_muestras):
            tau = k / (total_muestras - 1)
            s = s_quintica_tau(tau)

            servos = s_ini + s * (s_fin - s_ini)
            servos = clamp_servos(servos)

            if k == 0:
                servos = s_ini.copy()
            elif k == total_muestras - 1:
                servos = s_fin.copy()

            muestras.append([float(x) for x in servos])

        return muestras, T_real

    def analizar_muestras(self, muestras: List[List[float]], rate_hz: float) -> Tuple[float, float, float, float]:
        """
        Retorna:
        - delta maximo general entre publicaciones
        - velocidad maxima general aproximada
        - delta maximo del servo 3
        - velocidad maxima del servo 3 aproximada
        """
        if len(muestras) < 2:
            return 0.0, 0.0, 0.0, 0.0

        arr = np.array(muestras, dtype=float)
        diffs = np.abs(np.diff(arr, axis=0))

        max_delta = float(np.max(diffs))
        max_speed = max_delta * rate_hz

        servo3_diffs = diffs[:, 2]
        servo3_max_delta = float(np.max(servo3_diffs))
        servo3_max_speed = servo3_max_delta * rate_hz

        return max_delta, max_speed, servo3_max_delta, servo3_max_speed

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
        log_intermediate = bool(self.get_parameter('log_intermediate_points').value)
        log_every = max(1, int(self.get_parameter('log_every_n_samples').value))
        min_publish_delta = float(self.get_parameter('min_publish_delta_deg').value)

        servos_ini = q_to_servos(q_ini)
        servos_fin = q_to_servos(q_fin)

        muestras, T_real = self.generar_servos_intermedios(
            servos_ini,
            servos_fin,
            segment_time,
            rate_hz,
        )

        total = len(muestras)
        dt = 1.0 / rate_hz

        max_delta, max_speed, servo3_delta, servo3_speed = self.analizar_muestras(muestras, rate_hz)

        self.get_logger().info(
            f'Tramo {segmento_idx}: {nombre_ini} -> {nombre_fin} | '
            f'{total} muestras | T={T_real:.2f} s | '
            f'delta_max={max_delta:.3f} deg | v_max={max_speed:.2f} deg/s | '
            f'servo3_delta_max={servo3_delta:.3f} deg | servo3_v_max={servo3_speed:.2f} deg/s | '
            f'garra {garra_deg:.1f} deg'
        )

        last_published = None
        next_time = time.monotonic()

        for k, servos in enumerate(muestras, start=1):
            if not rclpy.ok():
                break

            servos_np = np.array(servos, dtype=float)

            should_publish = False

            if k == 1 or k == total:
                should_publish = True
            elif last_published is None:
                should_publish = True
            else:
                delta_pub = float(np.max(np.abs(servos_np - last_published)))
                if delta_pub >= min_publish_delta:
                    should_publish = True

            if should_publish:
                etiqueta = None

                if log_intermediate and (k == 1 or k == total or k % log_every == 0):
                    etiqueta = f'Tramo {segmento_idx} muestra {k}/{total}'

                self.publicar_servos(
                    servos,
                    garra_deg,
                    etiqueta=etiqueta,
                    segmento=segmento_idx,
                    muestra=k,
                    total_muestras=total,
                )

                last_published = servos_np.copy()

            rclpy.spin_once(self, timeout_sec=0.0)

            next_time += dt
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0.0:
                time.sleep(sleep_time)

        self.publicar_servos(servos_fin, garra_deg, f'{nombre_fin} alcanzado')

    # =====================================================
    # Garra
    # =====================================================

    def ejecutar_evento_garra(
        self,
        accion: str,
        q_actual: np.ndarray,
        garra_actual: float,
        etiqueta_evento: str,
    ) -> float:
        if accion is None:
            return garra_actual

        accion = str(accion).strip().lower()

        if accion in ['mantener', 'none', 'ninguno', '']:
            return garra_actual

        abierta, cerrada = self.get_gripper_angles()
        espera = float(self.get_parameter('gripper_wait').value)

        if accion == 'abrir':
            nueva_garra = abierta
            self.get_logger().info(f'{etiqueta_evento}: ABRIR garra')
        elif accion == 'cerrar':
            nueva_garra = cerrada
            self.get_logger().info(f'{etiqueta_evento}: CERRAR garra')
        else:
            self.get_logger().warn(f'{etiqueta_evento}: accion no reconocida: {accion}')
            return garra_actual

        self.publicar_durante_q(q_actual, nueva_garra, espera, etiqueta_evento)
        return nueva_garra

    # =====================================================
    # Ejecucion completa
    # =====================================================

    def ejecutar(self):
        p1 = self.get_parameter('p1').value
        p2 = self.get_parameter('p2').value

        rate_hz = float(self.get_parameter('rate_hz').value)
        segment_time = float(self.get_parameter('segment_time').value)

        hold_start = float(self.get_parameter('hold_start').value)
        hold_p1 = float(self.get_parameter('hold_p1').value)
        hold_p2 = float(self.get_parameter('hold_p2').value)

        usar_postura_inicial = bool(self.get_parameter('usar_postura_inicial_al_arrancar').value)

        if rate_hz <= 0.0:
            self.get_logger().error('rate_hz debe ser mayor que cero.')
            return

        if segment_time < 0.0:
            self.get_logger().error('segment_time no puede ser negativo.')
            return

        self.get_logger().info('Calculando IK de P1 y P2 solo con posicion XYZ...')

        q1 = self.resolver_punto('P1', p1, self.q_seed)
        if q1 is None:
            self.get_logger().error('No se pudo calcular P1.')
            return

        q2 = self.resolver_punto('P2', p2, q1)
        if q2 is None:
            self.get_logger().error('No se pudo calcular P2.')
            return

        self.get_logger().info('Resumen de trayectoria:')
        self.get_logger().info(
            f'  INICIO: servos = {[round(s, 2) for s in q_to_servos(self.q_inicial)]}'
        )
        self.get_logger().info(
            f'  P1: servos = {[round(s, 2) for s in q_to_servos(q1)]}'
        )
        self.get_logger().info(
            f'  P2: servos = {[round(s, 2) for s in q_to_servos(q2)]}'
        )

        if bool(self.get_parameter('wait_for_esp32').value):
            if not self.wait_for_esp32_feedback():
                self.get_logger().error(
                    'Trayectoria cancelada para evitar movimiento sin comunicacion inicial con ESP32.'
                )
                return
            self.get_logger().info('Feedback inicial confirmado.')
        else:
            self.get_logger().warn('wait_for_esp32=False: se ejecutara sin verificar feedback inicial de ESP32.')

        time.sleep(1.0)

        garra_actual = self.initial_gripper()

        if usar_postura_inicial:
            self.publicar_durante_q(
                self.q_inicial,
                garra_actual,
                hold_start,
                'INICIO servos [90, 0, 180, 90]',
            )

            self.mover_segmento(
                self.q_inicial,
                q1,
                garra_actual,
                'INICIO',
                'P1',
                segment_time,
                rate_hz,
                segmento_idx=1,
            )
        else:
            self.get_logger().warn(
                'usar_postura_inicial_al_arrancar=False: se asume que el brazo ya esta en P1.'
            )
            self.publicar_durante_q(q1, garra_actual, hold_start, 'P1 asumido como inicio')

        garra_actual = self.ejecutar_evento_garra(
            str(self.get_parameter('evento_p1').value),
            q1,
            garra_actual,
            'Evento al llegar a P1',
        )

        self.publicar_durante_q(q1, garra_actual, hold_p1, 'P1 pausa')

        self.mover_segmento(
            q1,
            q2,
            garra_actual,
            'P1',
            'P2',
            segment_time,
            rate_hz,
            segmento_idx=2,
        )

        garra_actual = self.ejecutar_evento_garra(
            str(self.get_parameter('evento_p2').value),
            q2,
            garra_actual,
            'Evento al llegar a P2',
        )

        self.publicar_durante_q(q2, garra_actual, hold_p2, 'P2 final')

        self.get_logger().info('Prueba de dos puntos finalizada.')


def main(args=None):
    rclpy.init(args=args)
    node = TrayectoriaDosPuntosServo3Debug()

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
