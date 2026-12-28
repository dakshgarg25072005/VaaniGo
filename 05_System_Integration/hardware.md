# Raspberry Pi 4 wiring and controls

![Final VaaniGo hardware with breadboard controls, Raspberry Pi, microphone and speaker](model.webp)

The photograph shows the completed breadboard prototype. Use the table for wiring. The Python code uses Broadcom (BCM) GPIO numbering, and the header column gives the corresponding physical pin numbers.

Power off the Pi and disconnect its supply before changing wires. Use a common ground with the breadboard. Never connect a GPIO input directly to a 5 V supply.

| Control | BCM GPIO | Physical header pin | Connection |
| --- | ---: | ---: | --- |
| Power switch | 3 | 5 | Normally open momentary button to GND (pin 6) |
| Record switch | 17 | 11 | Normally open momentary button to GND |
| Red LED | 24 | 18 | GPIO through its own 330 Ω series resistor to LED anode, cathode to GND |
| Green LED | 27 | 13 | Same LED arrangement |
| White LED | 22 | 15 | Same LED arrangement |
| Yellow LED | 23 | 16 | Same LED arrangement |

The 330 Ω resistor is a recommended value for replicating the indicators. The original build used a separate series resistor for every LED. The buttons use internal pull-ups. GPIO3 is also an I²C pin, so reserve it for the power button and keep competing I²C peripherals off this pin. Check continuity with a multimeter if a button appears to be stuck. Use the `pinout` command on the Pi to confirm the header orientation.

## Operation

| Indicator | Meaning |
| --- | --- |
| Red | Application is running, including while models load |
| Green | Ready for a new recording |
| White | Recording for seven seconds |
| Yellow (steady) | Processing and playback |
| Yellow (blinking) | Error, for approximately three seconds |
| Red turns off | Application has stopped |

A short press of the recording button starts one recording when green is on. Presses while busy are ignored. The speaker plays one two-second tone at startup and a quiet two-second wake tone before each translated sentence. A three-second hold of the power button requests a stop. When the button is released, a three-second shutdown tone plays, the LEDs go off, and the service requests a safe OS shutdown.

With the Pi held in the appropriate halt state and its supply still connected, briefly pressing the GPIO3 switch can wake the Pi 4. Check `WAKE_ON_GPIO` and `POWER_OFF_ON_HALT` in `rpi-eeprom-config` against the [Raspberry Pi bootloader documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#WAKE_ON_GPIO). GPIO3 does not switch the external power supply or boot a board with no power.

The power control defaults to a test mode when running the standalone script manually. Only the explicit `--shutdown` flag allows it to request a system halt. Before removing power after shutdown, wait for the board to finish halting and storage activity to cease. If power is lost, reconnect the supply and allow it to boot normally.

## Prototype components

- Raspberry Pi 4 Model B (4 GB)
- 5 V, 3 A USB-C power supply and cooling module
- 32 GB USB boot drive with 64-bit Raspberry Pi OS
- USB PCM2902 audio input and microphone
- M412SP Bluetooth speaker
- Breadboard, two momentary switches, four LEDs, resistors and jumper wires

This is a breadboard prototype. A permanent enclosure and secure wiring would be needed for mobile use.
