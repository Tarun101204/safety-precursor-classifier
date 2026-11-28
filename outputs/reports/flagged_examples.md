# 10 Flagged-Report Examples (Outcome-Masked Precursor Triage)

Operating threshold (validation Recall >= 0.85): `0.1473`

## Example 1 — Top-Confidence True Positive
- **DOCUMENT_NO:** `220170260023`
- **Precursor Probability:** `0.9992` (Raw model: `0.9966`)
- **Actual Outcome:** `SIF (1)` | Code `02` (PERM TOT OR PERM PRTL DISABLTY)
- **Physical Hazard Tags:** Unclassified / General Operational

> Employee was assisting in the process of installing waterline when the accident occurred. EE had left hand inside the waterline in an attempt to align it when another employee pushed the waterline inadvertently smashing left pinky finger between the waterline and the rib, causing the tip of the finger to be removed.

## Example 2 — Top-Confidence True Positive
- **DOCUMENT_NO:** `220173390025`
- **Precursor Probability:** `0.9991` (Raw model: `1.0000`)
- **Actual Outcome:** `SIF (1)` | Code `02` (PERM TOT OR PERM PRTL DISABLTY)
- **Physical Hazard Tags:** Unclassified / General Operational

> Inadvertent movement of load crushing contractors fingers in wire rope rigging resulting in the amputation of pinky finger.

## Example 3 — Top-Confidence True Positive
- **DOCUMENT_NO:** `220003620014`
- **Precursor Probability:** `0.9982` (Raw model: `0.9903`)
- **Actual Outcome:** `SIF (1)` | Code `02` (PERM TOT OR PERM PRTL DISABLTY)
- **Physical Hazard Tags:** Unclassified / General Operational

> EMPLOYEE LOST RIGHT MIDDLE FINGER TIP WHEN HIS GLOVED HAND CAME IN CONTACT WITH AN OPERATING ROTARY AIRLOCK FEEDER. HE WAS ATTEMPTING TO CLEAN A CLAY POWDER BLOCKAGE AT A CLEAN OUT PORT.

## Example 4 — Top-Confidence True Positive
- **DOCUMENT_NO:** `220092230019`
- **Precursor Probability:** `0.9963` (Raw model: `0.9859`)
- **Actual Outcome:** `SIF (1)` | Code `02` (PERM TOT OR PERM PRTL DISABLTY)
- **Physical Hazard Tags:** Caught-In / Machinery & Pinch, Electrical & Arc Energy

> Employee was helping direct a motor which was being lifted by a 2/1 directional pulley rigging. Employee had left hand on stationery cable & right hand reaching for motor, when left pinky finger went into traveling pulley, removing tip of finger just below nail.

## Example 5 — Borderline Threshold Flag
- **DOCUMENT_NO:** `220071520003`
- **Precursor Probability:** `0.1473` (Raw model: `0.0905`)
- **Actual Outcome:** `Non-SIF (0)` | Code `03` (DAYS AWAY FROM WORK ONLY)
- **Physical Hazard Tags:** Struck-By / Falling Object

> EE was attempting to change a broken dog-bone on the longwall, when a peice of rock fell on top of shield # 128 and stuck EE in the back. EE went on lost time on 5/29/2007.

## Example 6 — Borderline Threshold Flag
- **DOCUMENT_NO:** `220252120004`
- **Precursor Probability:** `0.1474` (Raw model: `0.1493`)
- **Actual Outcome:** `Non-SIF (0)` | Code `03` (DAYS AWAY FROM WORK ONLY)
- **Physical Hazard Tags:** Unclassified / General Operational

> Worker was positioning 10-inch plastic pipe into a 412 Fusion machine to be fused to another piece of pipe. On doing so, EE pinched EE's left pinky finger between the pipe causing a fracture to EE's knuckle.

## Example 7 — Borderline Threshold Flag
- **DOCUMENT_NO:** `220130080017`
- **Precursor Probability:** `0.1474` (Raw model: `0.0711`)
- **Actual Outcome:** `Non-SIF (0)` | Code `06` (NO DYS AWY FRM WRK,NO RSTR ACT)
- **Physical Hazard Tags:** Fall From Height

> Employees was removing loose finger from the raise. The finger had dust on it and slipped out of his hand mashing left middle finger. This area is a limited space area and does not provide a means of utilizing additional hoisting equipment, meaning the process of this repair requires manual handling.

## Example 8 — High-Confidence False Positive / Uninjured Near-Miss
- **DOCUMENT_NO:** `220090260064`
- **Precursor Probability:** `0.9108` (Raw model: `0.7577`)
- **Actual Outcome:** `Non-SIF (0)` | Code `00` (ACCIDENT ONLY)
- **Physical Hazard Tags:** Unclassified / General Operational

> A blasting accident occurred when the 2500 Hitachi shovel contacted an undented primer in an area that had been shot. This accident resulted in no injury to anyone.

## Example 9 — High-Confidence False Positive / Uninjured Near-Miss
- **DOCUMENT_NO:** `220041490019`
- **Precursor Probability:** `0.9048` (Raw model: `0.8910`)
- **Actual Outcome:** `Non-SIF (0)` | Code `00` (ACCIDENT ONLY)
- **Physical Hazard Tags:** Unclassified / General Operational

> UNKNOWN, CHANGED MULTIPLE PARTS.

## Example 10 — High-Confidence False Positive / Uninjured Near-Miss
- **DOCUMENT_NO:** `220000210027`
- **Precursor Probability:** `0.8915` (Raw model: `0.0995`)
- **Actual Outcome:** `Non-SIF (0)` | Code `00` (ACCIDENT ONLY)
- **Physical Hazard Tags:** Fire / Explosion / Gas

> FLARE UP AND OR IGNITION OF METHANE GAS IN THE FACE OF O-ENTRY. POSSIBLE CAUSED WHEN THE MINER OPERATOR WAS TRIMMING BOTTOM ROCK.
