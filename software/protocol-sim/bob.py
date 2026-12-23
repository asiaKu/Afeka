"""
bob.py - Bob's side of the BB84 simulation (stage 1)

Run AFTER alice.py, in a second terminal:
    Windows:  py bob.py --port COM4
    Mac:      python3 bob.py --port /dev/cu.usbmodem1401
Options:  --host 127.0.0.1   --tcp-port 5000
          --noise 5   simulated channel errors in percent (0-50)
          --eve       simulated intercept-resend eavesdropper
"""

import argparse

from common import (BASIS_NAME, BOB_ANGLE_DEG, DEFAULT_TCP_PORT,
                    QBER_THRESHOLD, Arduino, Link, connect_with_retry,
                    key_hash, print_summary, random_bit)


def main():
    parser = argparse.ArgumentParser(description="BB84 simulation - Bob")
    parser.add_argument("--port", required=True,
                        help="serial port of Bob's Uno, e.g. COM4 or /dev/cu.usbmodem1401")
    parser.add_argument("--host", default="127.0.0.1", help="Alice's address")
    parser.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT)
    parser.add_argument("--noise", type=int, default=0,
                        help="simulated channel error rate in percent (0-50)")
    parser.add_argument("--eve", action="store_true",
                        help="simulate an intercept-resend eavesdropper")
    args = parser.parse_args()

    # ---- Step 1: connect to Bob's Arduino and set the simulation -----
    arduino = Arduino(args.port, "BOB")
    arduino.command("PING", "PONG BOB")
    arduino.command(f"NOISE {args.noise}", "OK NOISE")
    arduino.command(f"EVE {1 if args.eve else 0}", "OK EVE")

    # ---- Step 2: connect to Alice over the public channel ------------
    print(f"[BOB] Connecting to Alice at {args.host}:{args.tcp_port} ...")
    link = Link(connect_with_retry(args.host, args.tcp_port))
    link.send("HELLO")
    n = link.recv("START")["n"]
    print(f"[BOB] Connected. Expecting {n} photons."
          f"{'  (EVE ON)' if args.eve else ''}"
          f"{f'  (noise {args.noise}%)' if args.noise else ''}\n")

    # ---- Step 3: quantum transmission, one photon at a time ----------
    bases, results = [], []          # results[i] = 0, 1, or None (no valid click)
    timeouts_in_a_row = 0
    for i in range(n):
        basis = random_bit()
        arduino.command(f"ARM {basis}", "OK ARM")   # ready to measure
        link.send("READY", i=i)                     # tell Alice to fire

        det = arduino.readline()                    # "DET d0 d1 [TIMEOUT]"
        sent = link.recv("SENT")
        if sent["i"] != i:
            raise RuntimeError(f"Out of sync: Bob at {i}, Alice at {sent['i']}")

        parts = det.split()
        if len(parts) < 3 or parts[0] != "DET":
            raise RuntimeError(f"Unexpected reply from Bob's Arduino: {det!r}")
        d0, d1 = int(parts[1]), int(parts[2])

        if d0 + d1 == 1:                 # exactly one detector clicked
            bit = d1
            timeouts_in_a_row = 0
            note = ""
        else:                            # none (or both) - unusable
            bit = None
            note = "  <- no pulse" if "TIMEOUT" in parts else "  <- both detectors"
            if "TIMEOUT" in parts:
                timeouts_in_a_row += 1
                if timeouts_in_a_row == 3:
                    print("  !! 3 timeouts in a row: check the D7->D2 wire and GND")

        bases.append(basis)
        results.append(bit)
        print(f"  #{i:3d}  basis={BASIS_NAME[basis]} ({BOB_ANGLE_DEG[basis]:2d} deg)  "
              f"detectors=({d0},{d1})  bit={'-' if bit is None else bit}{note}")

    # ---- Step 4: sifting --------------------------------------------
    # Bob reveals his bases only (never his bits); None = discard.
    public_bases = [b if r is not None else None for b, r in zip(bases, results)]
    link.send("BOB_BASES", bases=public_bases)
    alice_bases = link.recv("ALICE_BASES")["bases"]
    sifted = [i for i in range(n)
              if results[i] is not None and bases[i] == alice_bases[i]]
    valid = sum(r is not None for r in results)

    # ---- Step 5: error check on Alice's random sample ----------------
    msg = link.recv("SAMPLE")
    sample, alice_sample_bits = msg["indices"], msg["bits"]
    errors = sum(results[i] != b for i, b in zip(sample, alice_sample_bits))
    qber = errors / len(sample) if sample else 1.0
    link.send("QBER", qber=qber, errors=errors, sample_size=len(sample))

    # ---- Step 6: final key and check -------------------------------
    revealed = set(sample)
    key = [results[i] for i in sifted if i not in revealed]
    decision = link.recv("DECISION")
    keys_match = decision["key_hash"] == key_hash(key)
    link.send("KEY_CHECK", match=keys_match)
    accepted = decision["accepted"] and qber <= QBER_THRESHOLD

    print_summary("BOB", n, valid, len(sifted), len(sample), errors, qber, key,
                  accepted, keys_match)

    link.close()
    arduino.close()


if __name__ == "__main__":
    main()
