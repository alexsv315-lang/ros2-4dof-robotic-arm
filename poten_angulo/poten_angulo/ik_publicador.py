#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np

from std_msgs.msg import Float32MultiArray

from cinematica_directa import fk_from_q, rad_to_servo
from cinematica_inversa import ik_dls
from restricciones import limitar_q, dentro_workspace, validar_solucion


class IKPublisher(Node):

    def __init__(self):
        super().__init__('ik_publicador')

        self.publisher = self.create_publisher(
            Float32MultiArray,
            'servo_angles',
            10
        )

        self.get_logger().info("Nodo IK Publicador iniciado")

        # semilla inicial
        self.q0 = np.array([0.0, 0.0, 0.0, 0.0])

    def calcular_y_publicar(self, xd):

        # 🔒 1. validar workspace
        if not dentro_workspace(xd):
            self.get_logger().warn("Punto fuera del workspace → NO se mueve")
            return

        # 🤖 2. IK
        q_sol, _ = ik_dls(fk_from_q, self.q0, xd)

        # 🔒 3. limitar joints
        q_sol = limitar_q(q_sol)

        # 🔍 4. validar resultado
        ok, error = validar_solucion(xd, fk_from_q, q_sol)

        # 🚫 5. BLOQUEO POR ERROR
        if error > 2.0:
            self.get_logger().warn(
                f"Error alto ({error:.2f} cm) → movimiento cancelado"
            )
            return

        # 🎯 6. convertir a servos
        servos = [rad_to_servo(qi) for qi in q_sol]
        servos = np.clip(servos, 0, 180)

        # 📡 7. publicar
        msg = Float32MultiArray()
        msg.data = [float(s) for s in servos]

        self.publisher.publish(msg)

        # logs
        self.get_logger().info(f"Publicado: {msg.data}")
        self.get_logger().info(f"Error final: {error:.4f} cm")

        if not ok:
            self.get_logger().warn("Movimiento impreciso (pero permitido)")

        # 🔁 8. actualizar semilla (mejora convergencia)
        self.q0 = q_sol


# =========================================================
# INPUT
# =========================================================

def pedir_posicion():
    while True:
        try:
            x = float(input("  X (cm): "))
            y = float(input("  Y (cm): "))
            z = float(input("  Z (cm): "))
            return np.array([x, y, z])
        except ValueError:
            print("[ERROR] Entrada inválida")


# =========================================================
# MAIN
# =========================================================

def main(args=None):

    rclpy.init(args=args)
    node = IKPublisher()

    print("=" * 50)
    print("   IK + PUBLICADOR ROS2 (SEGURO)")
    print("=" * 50)

    try:
        while rclpy.ok():

            print("\nIngresa posición objetivo:")
            xd = pedir_posicion()

            node.calcular_y_publicar(xd)

            otra = input("\n¿Otra posición? (s/n): ").lower()
            if otra == 'n':
                break

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

