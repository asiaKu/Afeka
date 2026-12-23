// =====================================================================
//  bob_arduino.ino  -  BB84 simulation, stage 1 (simulated optics)
//  Board: Arduino Uno  -  BOB
//
//  The PC (bob.py) chooses Bob's basis and arms this board. When Alice's
//  pulse arrives on D2, this board plays the part of the optics
//  (Bob's polarizer + PBS + two detectors) and reports which detector
//  "clicked".
//
//  Serial protocol: 115200 baud, one text command per line ending in '\n'
//    PING           -> PONG BOB
//    ARM <0|1>      -> OK ARM <b>      wait for one pulse, measuring in basis
//                                      0 = '+' (0 deg) or 1 = 'x' (45 deg)
//                     then later:  DET <d0> <d1>          (pulse received)
//                     or:          DET 0 0 TIMEOUT        (no pulse in 2 s)
//    NOISE <0..50>  -> OK NOISE <p>    simulated channel error, percent
//    EVE <0|1>      -> OK EVE <e>      simulated intercept-resend eavesdropper
//
//  DET reports each detector separately: "DET 1 0" = detector "0" clicked,
//  "DET 0 1" = detector "1" clicked. Later, with real detectors, "DET 1 1"
//  (both = coincidence) or "DET 0 0" can also happen, so the format keeps
//  every detector visible.
//
//  Wiring (signals come from Alice through 1 kOhm resistors, GND direct):
//    D2 <- Alice D7 (pulse)   D4 <- Alice D8   D5 <- Alice D9   GND - GND
// =====================================================================

const long BAUD = 115200;

const uint8_t PIN_PULSE_IN = 2;   // must be 2 or 3 on the Uno (interrupt pin)
const uint8_t PIN_POL_A_IN = 4;   // Alice's angle code bit 0 (SIMULATION ONLY)
const uint8_t PIN_POL_B_IN = 5;   // Alice's angle code bit 1 (SIMULATION ONLY)

const unsigned long ARM_TIMEOUT_MS = 2000;
const unsigned long LED_MS = 40;

// ----- state shared with the interrupt -----
volatile bool armed = false;      // waiting for a pulse?
volatile bool pulseSeen = false;  // set by the interrupt

uint8_t bobBasis = 0;             // 0 = '+', 1 = 'x'
unsigned long armedAt = 0;
uint8_t noisePercent = 0;
bool eveOn = false;

// function declarations (defined below)
void readSerial();
void handleCommand(String cmd);
uint8_t measure(uint8_t stBasis, uint8_t stBit, uint8_t measBasis);
void measureAndReport();

String inputLine;
bool ledOn = false;
unsigned long ledOnAt = 0;

// Interrupt: runs the instant D2 goes LOW -> HIGH.
void onPulse() {
  if (armed && !pulseSeen) {
    pulseSeen = true;
  }
}

// ---------------------------------------------------------------------
void setup() {
  pinMode(PIN_PULSE_IN, INPUT);
  pinMode(PIN_POL_A_IN, INPUT);
  pinMode(PIN_POL_B_IN, INPUT);
  pinMode(LED_BUILTIN, OUTPUT);

  attachInterrupt(digitalPinToInterrupt(PIN_PULSE_IN), onPulse, RISING);

  // Seed for the 50/50 outcome when bases differ (simulates quantum chance).
  randomSeed(analogRead(A0) ^ micros());

  Serial.begin(BAUD);
  inputLine.reserve(32);
  Serial.println("READY BOB");
}

// ---------------------------------------------------------------------
void loop() {
  readSerial();

  if (armed) {
    if (pulseSeen) {
      armed = false;
      measureAndReport();
    } else if (millis() - armedAt >= ARM_TIMEOUT_MS) {
      armed = false;
      Serial.println("DET 0 0 TIMEOUT");
    }
  }

  if (ledOn && millis() - ledOnAt >= LED_MS) {
    digitalWrite(LED_BUILTIN, LOW);
    ledOn = false;
  }
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      handleCommand(inputLine);
      inputLine = "";
    } else if (inputLine.length() < 31) {
      inputLine += c;
    }
  }
}

// ---------------------------------------------------------------------
void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "PING") {
    Serial.println("PONG BOB");
  }
  else if (cmd == "ARM 0" || cmd == "ARM 1") {
    bobBasis = cmd.charAt(4) - '0';
    pulseSeen = false;        // clear first, then arm
    armedAt = millis();
    armed = true;
    Serial.print("OK ARM ");
    Serial.println(bobBasis);
  }
  else if (cmd.startsWith("NOISE ")) {
    int p = cmd.substring(6).toInt();
    if (p < 0 || p > 50) { Serial.println("ERR BAD_NOISE"); return; }
    noisePercent = p;
    Serial.print("OK NOISE ");
    Serial.println(noisePercent);
  }
  else if (cmd == "EVE 0" || cmd == "EVE 1") {
    eveOn = (cmd.charAt(4) == '1');
    Serial.print("OK EVE ");
    Serial.println(eveOn ? 1 : 0);
  }
  else {
    Serial.print("ERR UNKNOWN ");
    Serial.println(cmd);
  }
}

// ---------------------------------------------------------------------
// The simulated optics. Everything below replaces physics and will be
// replaced by reading the real detectors (analogRead) later.

// Measuring a state prepared in basis stBasis with value stBit,
// using measBasis: same basis -> certain result, different -> 50/50.
uint8_t measure(uint8_t stBasis, uint8_t stBit, uint8_t measBasis) {
  if (stBasis == measBasis) return stBit;
  return (uint8_t)random(2);
}

void measureAndReport() {
  // 1. read Alice's simulated polarization from the two wires
  uint8_t code = digitalRead(PIN_POL_A_IN) | (digitalRead(PIN_POL_B_IN) << 1);

  // 2. angle code -> basis and bit (same table as common.py)
  //    0: 0deg (+,0)   1: +45deg (x,1)   2: 90deg (+,1)   3: -45deg (x,0)
  uint8_t stBasis = (code == 1 || code == 3) ? 1 : 0;
  uint8_t stBit   = (code == 1 || code == 2) ? 1 : 0;

  // 3. optional eavesdropper: measures in a random basis and resends
  if (eveOn) {
    uint8_t eveBasis = (uint8_t)random(2);
    uint8_t eveBit = measure(stBasis, stBit, eveBasis);
    stBasis = eveBasis;
    stBit = eveBit;
  }

  // 4. Bob's measurement
  uint8_t bit = measure(stBasis, stBit, bobBasis);

  // 5. optional channel noise
  if (noisePercent > 0 && random(100) < noisePercent) bit ^= 1;

  // 6. report: detector "0" or detector "1" clicked
  Serial.print("DET ");
  Serial.print(bit == 0 ? 1 : 0);
  Serial.print(" ");
  Serial.println(bit == 1 ? 1 : 0);

  digitalWrite(LED_BUILTIN, HIGH);
  ledOn = true;
  ledOnAt = millis();
}
