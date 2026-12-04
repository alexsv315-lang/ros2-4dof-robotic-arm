import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class ServoControllerGarra(Node):
    """Controlador manual para 4 articulaciones + servo de garra.

    Publica siempre 5 valores en /servo_angles:
    [servo1, servo2, servo3, servo4, garra]

    La garra no tiene realimentacion ni PID en el ESP32. Solo recibe un angulo
    directo para abrir o cerrar.
    """

    INIT_SERVO1 = 90.0
    INIT_SERVO2 = 0.0
    INIT_SERVO3 = 180.0
    INIT_SERVO4 = 90.0

    # Calibra estos dos valores si tu garra abre/cierra al reves
    GARRA_CERRADA_DEG = 10.0
    GARRA_ABIERTA_DEG = 90.0
    INIT_GARRA = GARRA_CERRADA_DEG

    TOPIC_NAME = 'servo_angles'

    def __init__(self):
        super().__init__('servo_controller_garra')

        self.publisher = self.create_publisher(
            Float32MultiArray,
            self.TOPIC_NAME,
            10
        )

        # Estado actual que se vuelve a publicar cuando solo se mueve la garra.
        self.current_angles = [
            self.INIT_SERVO1,
            self.INIT_SERVO2,
            self.INIT_SERVO3,
            self.INIT_SERVO4,
            self.INIT_GARRA,
        ]

        self.get_logger().info('ServoControllerGarra iniciado ✅')
        self.get_logger().info('Publica en /servo_angles: [S1, S2, S3, S4, GARRA]')
        self.get_logger().info('Comandos disponibles:')
        self.get_logger().info('  90 45 120 60        -> mueve solo los 4 servos del brazo')
        self.get_logger().info('  90 45 120 60 80     -> mueve brazo y garra por angulo')
        self.get_logger().info('  90 45 120 60 abrir  -> mueve brazo y abre garra')
        self.get_logger().info('  90 45 120 60 cerrar -> mueve brazo y cierra garra')
        self.get_logger().info('  abrir / cerrar      -> mueve solo la garra')
        self.get_logger().info('  garra 80            -> manda angulo directo a la garra')
        self.get_logger().info('  estado              -> muestra la referencia actual')
        self.get_logger().info('  exit                -> salir')

        # Publica la posicion inicial para que el ESP32 conozca los 5 valores.
        self.publish_angles(self.current_angles)

        thread = threading.Thread(target=self.read_input, daemon=True)
        thread.start()

    # ── Utilidades ─────────────────────────────
    def clamp_angle(self, value):
        return max(0.0, min(180.0, float(value)))

    def gripper_angle_from_word(self, word):
        word = word.strip().lower()

        if word in ('abrir', 'abre', 'open', 'a'):
            return self.GARRA_ABIERTA_DEG

        if word in ('cerrar', 'cierra', 'close', 'c'):
            return self.GARRA_CERRADA_DEG

        return None

    def format_angles(self, angles):
        return (
            f'S1:{angles[0]:.1f} '
            f'S2:{angles[1]:.1f} '
            f'S3:{angles[2]:.1f} '
            f'S4:{angles[3]:.1f} '
            f'GARRA:{angles[4]:.1f}'
        )

    # ── Publicar angulos ───────────────────────
    def publish_angles(self, angles):
        msg = Float32MultiArray()
        msg.data = [float(a) for a in angles]

        self.publisher.publish(msg)

        self.get_logger().info(
            f'Enviado → {self.format_angles(msg.data)}'
        )

    # ── Procesar entrada de terminal ───────────
    def process_command(self, raw):
        text = raw.strip()

        if not text:
            return

        lower_text = text.lower()

        if lower_text == 'exit':
            self.get_logger().info('Saliendo...')
            rclpy.shutdown()
            return

        if lower_text == 'estado':
            self.get_logger().info(
                f'Estado actual → {self.format_angles(self.current_angles)}'
            )
            return

        # Caso 1: abrir/cerrar solamente la garra.
        gripper_word_angle = self.gripper_angle_from_word(lower_text)
        if gripper_word_angle is not None:
            self.current_angles[4] = gripper_word_angle
            self.publish_angles(self.current_angles)
            return

        tokens = text.split()

        # Caso 2: garra <angulo>, g <angulo>, gripper <angulo>.
        if tokens[0].lower() in ('garra', 'g', 'gripper'):
            if len(tokens) != 2:
                self.get_logger().warn('Uso correcto: garra <angulo_0_a_180>')
                return

            try:
                gripper_deg = self.clamp_angle(float(tokens[1]))
            except ValueError:
                self.get_logger().warn('El angulo de la garra debe ser numerico')
                return

            self.current_angles[4] = gripper_deg
            self.publish_angles(self.current_angles)
            return

        # Caso 3: 4 angulos del brazo, manteniendo la garra como esta.
        # Caso 4: 5 valores, donde el quinto puede ser angulo o abrir/cerrar.
        if len(tokens) not in (4, 5):
            self.get_logger().warn(
                'Ingresa 4 angulos, 5 valores, abrir, cerrar o garra <angulo>'
            )
            return

        try:
            arm_angles = [self.clamp_angle(float(v)) for v in tokens[:4]]
        except ValueError:
            self.get_logger().warn('Los 4 primeros valores deben ser angulos numericos')
            return

        gripper_deg = self.current_angles[4]

        if len(tokens) == 5:
            word_angle = self.gripper_angle_from_word(tokens[4])
            if word_angle is not None:
                gripper_deg = word_angle
            else:
                try:
                    gripper_deg = self.clamp_angle(float(tokens[4]))
                except ValueError:
                    self.get_logger().warn(
                        'El quinto valor debe ser un angulo, abrir o cerrar'
                    )
                    return

        self.current_angles = arm_angles + [gripper_deg]
        self.publish_angles(self.current_angles)

    # ── Leer input de terminal ────────────────
    def read_input(self):
        while rclpy.ok():
            try:
                raw = input('>> ')
                self.process_command(raw)

            except EOFError:
                break
            except Exception as exc:  # proteccion para no matar el hilo por un input raro
                self.get_logger().warn(f'No se pudo procesar el comando: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = ServoControllerGarra()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
