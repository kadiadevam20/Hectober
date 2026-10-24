"""Create a local HTTPS certificate so a phone browser will allow camera access over Wi-Fi.

Usage:  python scripts/make_cert.py [--ip 192.168.1.23] [--ip 192.168.1.50]

How it works (no paid domain, no cloud):
  1. Makes a throw-away "certificate authority" (CA) and signs one server certificate with it.
  2. Immediately DELETES the CA's private key (it is never written to disk), so nobody
     can use the CA you install on your phone to sign certificates for other sites.
  3. Writes certs/server.crt, certs/server.key and certs/phone-trust.crt.
     Only phone-trust.crt goes to your phone. server.key must stay on the laptop.

The certificate is valid for 90 days for: localhost, 127.0.0.1 and your LAN IP(s).
If your laptop's IP changes (new Wi-Fi, router restart) run this script again.
"""
import argparse
import datetime as dt
import ipaddress
import socket
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "certs"
DAYS = 90


def guess_lan_ip() -> str | None:
    """Find the address used for outgoing traffic (no packet is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _name(cn: str) -> x509.Name:
    return x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PathAware local"),
        x509.NameAttribute(NameOID.COMMON_NAME, cn),
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", action="append", default=[], help="laptop LAN IP (repeatable). Auto-detected if omitted.")
    args = ap.parse_args()

    ips = list(args.ip)
    if not ips:
        guessed = guess_lan_ip()
        if not guessed:
            print("Could not detect your LAN IP. Find it with `ipconfig` and run again with --ip <address>.")
            return 1
        ips = [guessed]
    try:
        ips = list(dict.fromkeys(i for i in ips if i != "127.0.0.1"))  # 127.0.0.1 is always included
        addrs = [ipaddress.ip_address(i) for i in ips]
    except ValueError as e:
        print(f"Invalid IP address: {e}")
        return 1

    now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = _name("PathAware local CA (" + now.strftime("%Y-%m-%d") + ")")
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now).not_valid_after(now + dt.timedelta(days=DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                                     key_encipherment=False, data_encipherment=False, key_agreement=False,
                                     encipher_only=False, decipher_only=False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )

    san = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))] + [x509.IPAddress(a) for a in addrs]
    srv_key = ec.generate_private_key(ec.SECP256R1())
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(_name("PathAware server")).issuer_name(ca_name).public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now).not_valid_after(now + dt.timedelta(days=DAYS))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=False, content_commitment=False,
                                     data_encipherment=False, key_agreement=True, key_cert_sign=False, crl_sign=False,
                                     encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    del ca_key  # the CA can never sign anything else

    OUT.mkdir(exist_ok=True)
    pem = serialization.Encoding.PEM
    (OUT / "server.crt").write_bytes(srv_cert.public_bytes(pem) + ca_cert.public_bytes(pem))
    (OUT / "server.key").write_bytes(srv_key.private_bytes(
        pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    (OUT / "phone-trust.crt").write_bytes(ca_cert.public_bytes(pem))

    print(f"Created certificates in {OUT}")
    print(f"  Valid for {DAYS} days for: localhost, 127.0.0.1, {', '.join(ips)}")
    print("  Copy ONLY certs/phone-trust.crt to your phone (see Quickstart). Never share server.key.")
    print("\nNext: set these in your .env file (or PowerShell) and start the server with LAN access:")
    print("  PATHAWARE_ALLOW_LAN=1")
    print("  PATHAWARE_SSL_CERT=certs/server.crt")
    print("  PATHAWARE_SSL_KEY=certs/server.key")
    print(f"\nThen on the phone open:  https://{ips[0]}:8000/camera")
    return 0


if __name__ == "__main__":
    sys.exit(main())
