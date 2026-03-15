// VisionWear AI — Arduino Strobe Sync
// Reads IR sensor pulse from rotating blade shaft.
// On each detected rotation, fires strobe LED for exactly 10 microseconds.
// This freezes the 7000 RPM blade for the webcam.

const int IR_PIN     = 2;   // IR sensor output → Arduino pin 2 (interrupt capable)
const int STROBE_PIN = 9;   // Strobe LED trigger → Arduino pin 9

volatile unsigned long lastPulse = 0;
volatile unsigned long period    = 0;

void onPulse() {
  unsigned long now = micros();
  period    = now - lastPulse;
  lastPulse = now;

  // Fire strobe for 10 microseconds — blade moves < 0.04mm in this time
  digitalWrite(STROBE_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(STROBE_PIN, LOW);
}

void setup() {
  Serial.begin(9600);
  pinMode(IR_PIN,     INPUT);
  pinMode(STROBE_PIN, OUTPUT);
  attachInterrupt(digitalPinToInterrupt(IR_PIN), onPulse, RISING);
}

void loop() {
  if (period > 0) {
    float rpm = 60000000.0 / period;  // Convert microseconds period to RPM
    Serial.print("RPM: ");
    Serial.println(rpm, 1);
  }
  delay(500);
}
