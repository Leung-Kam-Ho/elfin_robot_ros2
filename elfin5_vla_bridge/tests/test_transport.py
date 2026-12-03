from elfin5_vla_bridge.robot.transport import ElfinTcpTransport


class ProtocolClient:
    def __init__(self):
        self.commands = []

    def request(self, command):
        self.commands.append(command)
        if command == "ReadDCSStatus,;":
            return ["10"]
        if command == "ReadAcsActualPos,0,;":
            return ["0"] * 6
        if command == "ReadRobotState,0,;":
            return ["0", "1", "0", "0", "0", "0", "0", "0"]
        return []

    def close(self):
        pass


def test_transport_uses_servoj_degrees_and_controller_preflight():
    client = ProtocolClient()
    transport = ElfinTcpTransport(client=client)
    transport.connect()
    transport.start_servo(period_sec=0.04, lookahead_sec=0.1)
    transport.push_servo_j([1, 2, 3, 4, 5, 6])

    assert "ReadRobotState,0,;" in client.commands
    assert "StartServo,0,0.0400,0.1000,;" in client.commands
    assert "PushServoJ,0,1.000000,2.000000,3.000000,4.000000,5.000000,6.000000,;" in client.commands


def test_transport_rejects_negative_robot_index():
    try:
        ElfinTcpTransport(robot_id=-1, client=ProtocolClient())
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative robot id was accepted")


def test_transport_sends_existing_robotiq_tcp_command():
    client = ProtocolClient()
    transport = ElfinTcpTransport(client=client)
    transport.connect()
    transport.send_gripper_position_mm(140)

    assert "SetRobotiq,140,250,10,;" in client.commands
