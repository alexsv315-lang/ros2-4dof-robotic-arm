#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import matplotlib.pyplot as plt

from std_msgs.msg import Float32MultiArray

from cinematica_directa import forward_kinematics, fk_from_q, rad_to_servo
from cinematica_inversa import ik_dls
from restricciones import limitar_q, dentro_workspace, validar_solucion


class IKPublisher(Node):

    def __init__(self):
        super().__init__('ik_publicador_animado')

        self.publisher = self.create_publisher(
            Float32MultiArray,
            'servo_angles',
            10
        )

        self.get_logger().info("Nodo IK Publicador + Animación iniciado")

        # semilla inicial
        self.q0 = np.array([0.0, 0.0, 0.0, 0.0])

        # figura para animación
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111, projection='3d')


    # =========================================================
    # VISUALIZACIÓN
    # =========================================================
    def visualizar_robot(self, result):

        joints = result['joints']
        ef = result['end_effector']

        self.ax.cla()

        self.ax.set_xlabel('X (cm)')
        self.ax.set_ylabel('Y (cm)')
        self.ax.set_zlabel('Z (cm)')
        self.ax.set_title('Movimiento del Robot')

        self.ax.plot3D(joints[0], joints[1], joints[2], '-o', linewidth=3)
        self.ax.scatter(ef[0], ef[1], ef[2], s=80)

        self.ax.set_xlim(-40, 40)
        self.ax.set_ylim(-40, 40)
        self.ax.set_zlim(0, 50)

        self.ax.view_init(elev=30, azim=45)


    # =========================================================
    # ANIMACIÓN + PUBLICACIÓN
    # =========================================================
    def animar_y_publicar(self, q_start, q_end, steps=30):

        for i in range(steps + 1):

            alpha = i / steps
            q_interp = (1 - alpha) * q_start + alpha * q_end

            # limitar joints
            q_interp = limitar_q(q_interp)

            # convertir a servos
            servos = [rad_to_servo(qi) for qi in q_interp]
            servos = np.clip(servos, 0, 180)

            # FK para visualizar
            result = forward_kinematics(*servos, verbose=False)

            # dibujar
            self.visualizar_robot(result)
            plt.pause(0.05)

            # 📡 publicar en cada paso (movimiento suave real)
            msg = Float32MultiArray()
            msg.data = [float(s) for s in servos]
            self.publisher.publish(msg)

        plt.show(block=False)


    # =========================================================
    # IK + CONTROL
    # =========================================================
    def calcular_y_mover(self, xd):

        # 🔒 validar workspace
        if not dentro_workspace(xd):
            self.get_logger().warn("Punto fuera del workspace → NO se mueve")
            return

        # 🤖 IK
        q_sol, _ = ik_dls(fk_from_q, self.q0, xd)

        # 🔒 limitar joints
        q_sol = limitar_q(q_sol)

        # 🔍 validar solución
        ok, error = validar_solucion(xd, fk_from_q, q_sol)

        # 🚫 bloqueo por error
        if error > 2.0:
            self.get_logger().warn(
                f"Error alto ({error:.2f} cm) → movimiento cancelado"
            )
            return

        self.get_logger().info(f"Moviendo robot | Error: {error:.3f} cm")

        # 🎬 animar + publicar
        self.animar_y_publicar(self.q0, q_sol)

        # actualizar semilla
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
    print("   IK + ANIMACIÓN + ROS2")
    print("=" * 50)

    try:
        while rclpy.ok():

            print("\nIngresa posición objetivo:")
            xd = pedir_posicion()

            node.calcular_y_mover(xd)

            otra = input("\n¿Otra posición? (s/n): ").lower()
            if otra == 'n':
                break

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
