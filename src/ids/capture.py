
from scapy.all import sniff, IP, TCP, UDP, ICMP
from datetime import datetime


class TrafficCapture:

    def __init__(self, interface="ens33"):
        self.interface = interface

    def process_packet(self, packet):

        if IP not in packet:
            return

        source = packet[IP].src
        destination = packet[IP].dst
        protocol = packet[IP].proto
        size = len(packet)

        if TCP in packet:
            protocol_name = "TCP"
            source_port = packet[TCP].sport
            destination_port = packet[TCP].dport

        elif UDP in packet:
            protocol_name = "UDP"
            source_port = packet[UDP].sport
            destination_port = packet[UDP].dport

        elif ICMP in packet:
            protocol_name = "ICMP"
            source_port = None
            destination_port = None

        else:
            protocol_name = str(protocol)
            source_port = None
            destination_port = None

        print(
            f"[{datetime.now()}] "
            f"{source}:{source_port} -> "
            f"{destination}:{destination_port} | "
            f"{protocol_name} | {size} bytes"
        )

    def start(self):

        print(f"Capture démarrée sur {self.interface}")
        print("Appuyez sur CTRL+C pour arrêter.")

        sniff(
            iface=self.interface,
            prn=self.process_packet,
            store=False
        )


if __name__ == "__main__":

    capture = TrafficCapture(interface="ens33")

    try:
        capture.start()

    except KeyboardInterrupt:
        print("\nCapture arrêtée.")
