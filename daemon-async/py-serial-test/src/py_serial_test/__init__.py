import serial


def main() -> None:
    print("Hello from py-serial-test!")
    s = serial.Serial("COM11", 115200)
    while True:
        frame = s.read_until(b"\x00")  # COBS frame ends with 0x00
        print(frame.hex(" "))
