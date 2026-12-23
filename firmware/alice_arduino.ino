// =====================================================================
//  alice_arduino.ino  -  BB84 simulation, stage 1 (simulated optics)
//  Board: Arduino Uno (R3)  -  ALICE
//
//  The PC (alice.py) decides everything. This board only obeys commands.
//
//  Serial protocol: 115200 baud, one text command per line ending in '\n'
//    PING        -> PONG ALICE
//    POL <0..3>  -> OK POL <n>    put the simulated polarizer angle on D8/D9
//    FIRE        -> OK FIRE       send one "photon" = short HIGH pulse on D7
//    (anything else -> ERR ...)
//
//  Angle codes (D8 = bit A = LSB, D9 = bit B = MSB):
//    0 = 0 deg   1 = +45 deg   2 = 90 deg   3 = -45 deg
//
//  Wiring (each signal through a 1 kOhm resistor, GND direct):
//    D7 -> Bob D2 (pulse)   D8 -> Bob D4   D9 -> Bob D5   GND -> Bob GND
//  D8/D9 exist only in the simulation. In the real system D7 drives the
//  laser relay and the polarizer is moved by the PC (ELL14), not by wires.
// =====================================================================

const long BAUD = 115200;

const uint8_t PIN_PULSE = 7;   // "laser" pulse out
const uint8_t PIN_POL_A = 8;   // angle code bit 0
const uint8_t PIN_POL_B = 9;   // angle code bit 1

const unsigned int  PULSE_US = 1000;  // pulse width: 1 ms
const unsigned long LED_MS   = 40;    // how long L stays on after a FIRE

// function declarations (defined below)
void readSerial();
void handleCommand(String cmd);
void setPolarization(int code);
void firePulse();

String inputLine;              // characters received so far
bool ledOn = false;
unsigned long ledOnAt = 0;

// ---------------------------------------------------------------------
void setup() {
  pinMode(PIN_PULSE, OUTPUT);  digitalWrite(PIN_PULSE, LOW);
  pinMode(PIN_POL_A, OUTPUT);  digitalWrite(PIN_POL_A, LOW);
  pinMode(PIN_POL_B, OUTPUT);  digitalWrite(PIN_POL_B, LOW);
  pinMode(LED_BUILTIN, OUTPUT);

  Serial.begin(BAUD);
  inputLine.reserve(32);
  Serial.println("READY ALICE");     // the PC waits for this line
}

// ---------------------------------------------------------------------
void loop() {
  readSerial();

  // turn the L LED off a short time after a FIRE (without blocking)
  if (ledOn && millis() - ledOnAt >= LED_MS) {
    digitalWrite(LED_BUILTIN, LOW);
    ledOn = false;
  }
}

// Collect characters until '\n', then run the command.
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
    Serial.println("PONG ALICE");
  }
  else if (cmd.startsWith("POL ")) {
    // expect exactly one digit 0..3, e.g. "POL 2"
    if (cmd.length() != 5 || cmd.charAt(4) < '0' || cmd.charAt(4) > '3') {
      Serial.println("ERR BAD_POL");
      return;
    }
    int code = cmd.charAt(4) - '0';
    setPolarization(code);
    Serial.print("OK POL ");
    Serial.println(code);
  }
  else if (cmd == "FIRE") {
    firePulse();
    Serial.println("OK FIRE");
  }
  else {
    Serial.print("ERR UNKNOWN ");
    Serial.println(cmd);
  }
}

// Simulated polarizer: write the 2-bit angle code on D8 (LSB) and D9 (MSB).
void setPolarization(int code) {
  digitalWrite(PIN_POL_A, (code & 1) ? HIGH : LOW);
  digitalWrite(PIN_POL_B, (code & 2) ? HIGH : LOW);
}

// One "photon": a 1 ms HIGH pulse on D7. Bob catches the rising edge.
void firePulse() {
  digitalWrite(PIN_PULSE, HIGH);
  delayMicroseconds(PULSE_US);
  digitalWrite(PIN_PULSE, LOW);

  digitalWrite(LED_BUILTIN, HIGH);   // visible flash on L
  ledOn = true;
  ledOnAt = millis();
}
