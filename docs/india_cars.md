# openpilot car support in India

Checked against [comma.ai openpilot CARS.md](https://github.com/commaai/openpilot/blob/master/docs/CARS.md).

## Renault Kwid
**Not supported.** Zero Renault vehicles appear in official openpilot `CARS.md`.

## Budget / entry-level Indian cars
**Not supported.** Kwid, Alto, WagonR, Swift, Baleno, i20, Punch, non-ADAS Nexon, Brezza, Fronx, and Indian Polo lack factory Level 2 ADAS (electronic steering torque control and adaptive cruise over CAN bus). Without those factory actuators, openpilot cannot steer or brake the car.

## Cars sold in India that appear in official `CARS.md`
Caveat: comma.ai mainly validates US, EU, and SEA specs. Even when a model name matches, Indian trims often ship different radars, cameras, harnesses, or CAN firmware. Always verify an exact trim via route fingerprinting or community forks (like sunnypilot).

| Brand | Model (`CARS.md`) | Required package | India reality |
|---|---|---|---|
| Hyundai | Ioniq 5 (2022-24, incl. SEA) | All / HDA / HDA II | Closest official match |
| Hyundai | Tucson (2019-24) | SCC | Indian ADAS trim needs harness/CAN check |
| Kia | EV6 (2022-24, incl. SEA) | All / HDA / HDA II | Closest official match |
| Kia | Seltos (2021) | SCC | Older global spec; Indian facelift ADAS needs community verification |
| Kia | Carnival (2022-24) | SCC | Needs Indian trim verification |
| Toyota | Camry / Camry Hybrid (2018-24) | All | Needs Indian trim verification |
| Honda | City (Brazil only, 2023) | All | Indian City e:HEV / Elevate Sensing would need a community port |
| Volkswagen | Polo / T-Cross (2018-23) | ACC & Lane Assist | EU/global spec only; Indian Polo did not ship ACC/LKA |

Popular Indian ADAS trims like Creta, Verna, Sonet, Carens, and Innova Hycross are not in official `CARS.md` yet.

Running pure-vision benchmarks on Indian footage needs zero car hardware and works regardless of what you drive.
