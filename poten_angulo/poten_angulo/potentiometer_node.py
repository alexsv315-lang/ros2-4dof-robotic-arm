import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from sensor_msgs.msg import JointState
import math

class PotentiometerProcessor(Node):
    def __init__(self):
        super().__init__('potentiometer_processor')

        # ── Filtro EMA adaptativo ──────────────────────────────
        self.THRESHOLD_FAST = 150
        self.THRESHOLD_MED  = 50
        self.ALPHA_FAST = 0.8
        self.ALPHA_MED  = 0.5
        self.ALPHA_SLOW = 0.2

        # ── Calibración ADC ───────────────────────────────────
        self.POT1_ADC_MIN = 65.0;  self.POT1_ADC_MAX = 2124.0
        self.POT2_ADC_MIN = 65.0;  self.POT2_ADC_MAX = 2124.0
        self.POT3_ADC_MIN = 65.0;  self.POT3_ADC_MAX = 2124.0
        self.POT4_ADC_MIN = 65.0;  self.POT4_ADC_MAX = 2124.0

        # ── Límites joints para RViz ──────────────────────────
        self.JOINT_MIN = -math.pi / 2
        self.JOINT_MAX =  math.pi / 2

        # ── Rango real del potenciómetro ──────────────────────
        self.DEG_REAL_MIN = 0.0
        self.DEG_REAL_MAX = 180.0

        # ── Estado interno ─────────────────────────────────────
        self.ema_pot1 = None
        self.ema_pot2 = None
        self.ema_pot3 = None
        self.ema_pot4 = None

        self.pos_joint1 = 0.0
        self.pos_joint2 = 0.0
        self.pos_joint3 = 0.0
        self.pos_joint4 = 0.0

        # ── Subscribers ────────────────────────────────────────
        self.create_subscription(Float32, 'potentiometer1_value', self.callback_pot1, 10)
        self.create_subscription(Float32, 'potentiometer2_value', self.callback_pot2, 10)
        self.create_subscription(Float32, 'potentiometer3_value', self.callback_pot3, 10)
        self.create_subscription(Float32, 'potentiometer4_value', self.callback_pot4, 10)

        # ── Publisher ──────────────────────────────────────────
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.timer = self.create_timer(0.02, self.publish_joint_states)

        self.get_logger().info('Nodo potentiometer_processor iniciado ✅')

    # ── Filtro EMA adaptativo ──────────────────────────────────
    def apply_ema(self, new_value, previous_ema):
        if previous_ema is None:
            return new_value

        diff = abs(new_value - previous_ema)

        if diff > self.THRESHOLD_FAST:
            alpha = self.ALPHA_FAST
        elif diff > self.THRESHOLD_MED:
            alpha = self.ALPHA_MED
        else:
            alpha = self.ALPHA_SLOW

        return alpha * new_value + (1 - alpha) * previous_ema

    # ── Conversión ADC → grados reales ────────────────────────
    def raw_to_deg(self, raw, adc_min, adc_max):
        normalized = (raw - adc_min) / (adc_max - adc_min)
        normalized = max(0.0, min(1.0, normalized))
        return normalized * (self.DEG_REAL_MAX - self.DEG_REAL_MIN) + self.DEG_REAL_MIN

    # ── Conversión grados → radianes para RViz ────────────────
    def deg_to_rad_rviz(self, deg):
        return math.radians(deg - 90.0)

    # ── Publicar JointStates ──────────────────────────────────
    def publish_joint_states(self):
        msg = JointState()

        msg.header.stamp = self.get_clock().now().to_msg()

        msg.name = ['joint1', 'joint2', 'joint3', 'joint4']

        msg.position = [
            self.pos_joint1,
            self.pos_joint2,
            self.pos_joint3,
            self.pos_joint4
        ]

        self.joint_pub.publish(msg)

    # ── POT1 (invertido) ──────────────────────────────────────
    def callback_pot1(self, msg):

        self.ema_pot1 = self.apply_ema(msg.data, self.ema_pot1)

        deg = self.raw_to_deg(self.ema_pot1,
                              self.POT1_ADC_MIN,
                              self.POT1_ADC_MAX)

        # invertir ADC
        deg = self.DEG_REAL_MAX - deg

        self.pos_joint1 = self.deg_to_rad_rviz(deg)

        self.get_logger().info(
            f'Joint1 | Raw: {msg.data:.0f} | '
            f'Deg: {deg:.1f}° | '
            f'Rad RViz: {self.pos_joint1:.3f}'
        )

    # ── POT2 ──────────────────────────────────────────────────
    def callback_pot2(self, msg):

        self.ema_pot2 = self.apply_ema(msg.data, self.ema_pot2)

        deg = self.raw_to_deg(self.ema_pot2,
                              self.POT2_ADC_MIN,
                              self.POT2_ADC_MAX)

        self.pos_joint2 = self.deg_to_rad_rviz(deg)

        self.get_logger().info(
            f'Joint2 | Raw: {msg.data:.0f} | '
            f'Deg: {deg:.1f}° | '
            f'Rad RViz: {self.pos_joint2:.3f}'
        )

    # ── POT3 ──────────────────────────────────────────────────
    def callback_pot3(self, msg):

        self.ema_pot3 = self.apply_ema(msg.data, self.ema_pot3)

        deg = self.raw_to_deg(self.ema_pot3,
                              self.POT3_ADC_MIN,
                              self.POT3_ADC_MAX)

        self.pos_joint3 = self.deg_to_rad_rviz(deg)

        self.get_logger().info(
            f'Joint3 | Raw: {msg.data:.0f} | '
            f'Deg: {deg:.1f}° | '
            f'Rad RViz: {self.pos_joint3:.3f}'
        )

    # ── POT4 ──────────────────────────────────────────────────
    def callback_pot4(self, msg):

        self.ema_pot4 = self.apply_ema(msg.data, self.ema_pot4)

        deg = self.raw_to_deg(self.ema_pot4,
                              self.POT4_ADC_MIN,
                              self.POT4_ADC_MAX)

        self.pos_joint4 = self.deg_to_rad_rviz(deg)

        self.get_logger().info(
            f'Joint4 | Raw: {msg.data:.0f} | '
            f'Deg: {deg:.1f}° | '
            f'Rad RViz: {self.pos_joint4:.3f}'
        )


def main(args=None):

    rclpy.init(args=args)

    node = PotentiometerProcessor()

    rclpy.spin(node)

    rclpy.shutdown()


if __name__ == '__main__':
    main()
