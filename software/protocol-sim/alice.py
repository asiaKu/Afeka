"""
alice.py - Alice's side of the BB84 simulation (stage 1)

Run Alice FIRST, then Bob, in two separate terminals:
    Windows:  py alice.py --port COM3
    Mac:      python3 alice.py --port /dev/cu.usbmodem1301
Options:  --bits 64   --host 127.0.0.1   --tcp-port 5000
"""

import argparse
import socket

from common import (ANGLE_CODE, ANGLE_DEG, BASIS_NAME, DEFAULT_TCP_PORT,
                    QBER_THRESHOLD, SAMPLE_FRACTION, Arduino, Link, key_hash,
                    print_summary, random_bit, random_sample)


def main():
    parser = argparse.ArgumentParser(description="BB84 simulation - Alice")
    parser.add_argument("--port", required=True,
                        help="serial port of Alice's Uno, e.g. COM3 or /dev/cu.usbmodem1301")
    parser.add_argument("--bits", type=int, default=64, help="number of photons to send")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (0.0.0.0 when Bob is on another laptop)")
    parser.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT)
    args = parser.parse_args()

    # ---- Step 1: connect to Alice's Arduino ---------------------------
    arduino = Arduino(args.port, "ALICE")
    arduino.command("PING", "PONG ALICE")

    # ---- Step 2: open the public channel and wait for Bob -------------
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.tcp_port))
    server.listen(1)
    print(f"[ALICE] Waiting for Bob on {args.host}:{args.tcp_port} ...")
    conn, addr = server.accept()
    server.close()
    link = Link(conn)
    link.recv("HELLO")
    link.send("START", n=args.bits)
    print(f"[ALICE] Bob connected from {addr[0]}. Sending {args.bits} photons.\n")

    # ---- Step 3: quantum transmission, one photon at a time -----------
    n = args.bits
    bits, bases = [], []
    for i in range(n):
        bit, basis = random_bit(), random_bit()
        bits.append(bit)
        bases.append(basis)

        msg = link.recv("READY")                    # Bob is armed
        if msg["i"] != i:
            raise RuntimeError(f"Out of sync: Alice at {i}, Bob at {msg['i']}")

        code = ANGLE_CODE[(basis, bit)]
        arduino.command(f"POL {code}", "OK POL")    # set the "polarizer"
        arduino.command("FIRE", "OK FIRE")          # send the "photon"
        link.send("SENT", i=i)

        print(f"  #{i:3d}  bit={bit}  basis={BASIS_NAME[basis]}  "
              f"angle={ANGLE_DEG[code]:+4d} deg")

    # ---- Step 4: sifting - exchange bases over the public channel -----
    bob_bases = link.recv("BOB_BASES")["bases"]     # None = Bob got nothing
    link.send("ALICE_BASES", bases=bases)
    sifted = [i for i in range(n)
              if bob_bases[i] is not None and bob_bases[i] == bases[i]]
    valid = sum(b is not None for b in bob_bases)

    # ---- Step 5: error check on a random sample of the sifted bits ----
    k = max(1, round(len(sifted) * SAMPLE_FRACTION)) if sifted else 0
    sample = random_sample(sifted, k)
    link.send("SAMPLE", indices=sample, bits=[bits[i] for i in sample])
    result = link.recv("QBER")
    qber, errors = result["qber"], result["errors"]

    # ---- Step 6: final key = sifted bits that were not revealed -------
    revealed = set(sample)
    key = [bits[i] for i in sifted if i not in revealed]
    accepted = k > 0 and len(key) > 0 and qber <= QBER_THRESHOLD
    link.send("DECISION", accepted=accepted, key_hash=key_hash(key))
    keys_match = link.recv("KEY_CHECK")["match"]

    print_summary("ALICE", n, valid, len(sifted), k, errors, qber, key,
                  accepted, keys_match)

    link.close()
    arduino.close()


if __name__ == "__main__":
    main()
