"""
common.py - settings and helpers shared by alice.py and bob.py
BB84 simulation, stage 1 (simulated optics on two Arduino Unos)
"""

import hashlib
import json
import secrets
import socket
import time

import serial  # pip install pyserial

# ----------------------------------------------------------------------
# Settings (must match the Arduino sketches)
# ----------------------------------------------------------------------
BAUD = 115200
DEFAULT_TCP_PORT = 5000
QBER_THRESHOLD = 0.11      # abort if more than 11% errors in the sample
SAMPLE_FRACTION = 0.25     # share of sifted bits sacrificed to estimate QBER

PLUS, CROSS = 0, 1
BASIS_NAME = {PLUS: "+", CROSS: "x"}

# Single source of truth for the encoding (final report, pages 80-81):
#   '+' basis: bit 0 -> 0 deg,   bit 1 -> 90 deg
#   'x' basis: bit 0 -> -45 deg, bit 1 -> +45 deg
# The angle code is what alice_arduino writes on D8/D9 (simulation only).
ANGLE_CODE = {(PLUS, 0): 0, (CROSS, 1): 1, (PLUS, 1): 2, (CROSS, 0): 3}
ANGLE_DEG = {0: 0, 1: 45, 2: 90, 3: -45}
BOB_ANGLE_DEG = {PLUS: 0, CROSS: 45}


# ----------------------------------------------------------------------
# Randomness - the one place to swap in a QRNG later
# ----------------------------------------------------------------------
def random_bit():
    """0 or 1 from the operating system's cryptographic generator."""
    return secrets.randbelow(2)


def random_sample(items, k):
    """k distinct items, chosen at random, returned in order."""
    return sorted(secrets.SystemRandom().sample(items, k))


# ----------------------------------------------------------------------
# PC <-> Arduino (USB serial)
# ----------------------------------------------------------------------
class Arduino:
    """Text commands to one Arduino over USB, one line each way."""

    def __init__(self, port, name, read_timeout=3.0):
        self.name = name
        self.ser = serial.Serial(port, BAUD, timeout=read_timeout)
        self._wait_for_ready()

    def _wait_for_ready(self, seconds=8):
        # Opening the port resets the Uno. Its setup() ends by printing
        # "READY ...", so nothing is sent before that line arrives.
        deadline = time.time() + seconds
        while time.time() < deadline:
            line = self.readline()
            if line.startswith("READY"):
                print(f"[{self.name}] Arduino says: {line}")
                return
        raise RuntimeError(
            f"{self.name}: no READY line from the Arduino on {self.ser.port}. "
            "Wrong port, wrong sketch, or the Serial Monitor is still open?"
        )

    def readline(self):
        """One line from the Arduino, or '' if nothing came before the timeout."""
        return self.ser.readline().decode("ascii", errors="replace").strip()

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode("ascii"))

    def command(self, cmd, expect):
        """Send a command and check that the reply starts with `expect`."""
        self.send(cmd)
        reply = self.readline()
        if not reply.startswith(expect):
            raise RuntimeError(
                f"{self.name}: sent {cmd!r}, expected {expect!r}, got {reply!r}"
            )
        return reply

    def close(self):
        self.ser.close()


# ----------------------------------------------------------------------
# Alice <-> Bob public (classical) channel: TCP, one JSON object per line
# ----------------------------------------------------------------------
class Link:
    def __init__(self, sock):
        self.sock = sock
        self.file = sock.makefile("rw", encoding="utf-8", newline="\n")

    def send(self, kind, **fields):
        self.file.write(json.dumps({"type": kind, **fields}) + "\n")
        self.file.flush()

    def recv(self, expected):
        line = self.file.readline()
        if not line:
            raise ConnectionError("The other side closed the connection.")
        msg = json.loads(line)
        if msg.get("type") != expected:
            raise RuntimeError(f"Expected {expected!r} on the public channel, got {msg!r}")
        return msg

    def close(self):
        try:
            self.file.close()
        finally:
            self.sock.close()


def connect_with_retry(host, port, seconds=30):
    """Bob may start before Alice is listening, so keep trying for a while."""
    deadline = time.time() + seconds
    while True:
        try:
            return socket.create_connection((host, port), timeout=5)
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(1)


# ----------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------
def bits_to_str(bits):
    return "".join(str(b) for b in bits)


def key_hash(bits):
    """Short fingerprint of a key. Comparing fingerprints shows whether both
    keys are identical without sending the key itself. (A check for the
    demo; in a real system this step is replaced by error correction.)"""
    return hashlib.sha256(bits_to_str(bits).encode()).hexdigest()[:16]


def print_summary(name, n, valid, sifted, sample_size, errors, qber, key,
                  accepted, keys_match):
    pct = (lambda a, b: f"{a / b:.0%}" if b else "-")
    print("\n" + "=" * 60)
    print(f"[{name}] SUMMARY")
    print(f"  Photons sent               : {n}")
    print(f"  Valid detections at Bob    : {valid}")
    print(f"  Same basis (sifted key)    : {sifted}  ({pct(sifted, n)} of sent, expect ~50%)")
    print(f"  Sample checked for errors  : {sample_size}   errors: {errors}")
    print(f"  QBER                       : {qber:.1%}   (threshold {QBER_THRESHOLD:.0%})")
    print(f"  Final key length           : {len(key)}")
    print(f"  Final key                  : {bits_to_str(key)}")
    print(f"  Alice and Bob keys equal   : {'YES' if keys_match else 'NO'}")
    print(f"  RESULT                     : "
          f"{'KEY ACCEPTED' if accepted else 'KEY REJECTED (eavesdropper or too much noise)'}")
    print("=" * 60)
