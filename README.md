<div align="center">

# 🧤 Smart Speech Glove

### A Real-Time Wearable System for Translating Indian Sign Language into Spoken Hindi

*Camera-free • Signer-independent • Offline-capable • Under 300 ms latency*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Lite-orange)
![ESP32](https://img.shields.io/badge/MCU-ESP32-red)
![BLE](https://img.shields.io/badge/Link-BLE%204.2-informational)
![Accuracy](https://img.shields.io/badge/Accuracy-93.8%25-brightgreen)
![Latency](https://img.shields.io/badge/Latency-238%20ms-brightgreen)

**Capstone Project (CPG No. 2026-76) · Thapar Institute of Engineering and Technology, Patiala**
Computer Science and Engineering Department · BE Fourth Year · December 2026

</div>

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Challenges and Research Gaps](#-challenges-and-research-gaps)
4. [Objectives](#-objectives)
5. [Our Solution](#-our-solution)
6. [System Architecture](#-system-architecture)
7. [Hardware](#-hardware)
8. [Dataset](#-dataset)
9. [Algorithms and Methodology](#-algorithms-and-methodology)
10. [Results](#-results)
11. [Objectives Validation](#-objectives-validation)
12. [Technical Challenges We Faced](#-technical-challenges-we-faced-and-how-we-solved-them)
13. [Limitations](#-limitations)
14. [Future Work](#-future-work)
15. [Tech Stack](#-tech-stack)
16. [Getting Started](#-getting-started)
17. [Team](#-team)
18. [Acknowledgements](#-acknowledgements)

---

## 🌟 Project Overview

Sign language is the first and most natural language of millions of Deaf and hard-of-hearing (DHH) people. In India, the WHO estimates that about **63 million people** live with significant hearing impairment. Many of them use **Indian Sign Language (ISL)**, a complete visual language with its own vocabulary and grammar, but very few hearing people understand it.

The **Smart Speech Glove** is a low-cost wearable assistive device that removes the need for an interpreter. The signer wears a glove with **flex sensors** on the fingers and an **MPU-6050 IMU** on the back of the hand. An **ESP32** samples the sensors 200 times per second and streams the data over **Bluetooth Low Energy** to a host application. The host cleans the signal, detects each sign, recognises it with a **BiLSTM** neural network, builds a **grammatical Hindi sentence**, and **speaks it aloud**. The whole path from the end of a sign to the start of speech takes about a quarter of a second.

> **Why a glove and not a camera?** Cameras need good lighting, a fixed position and a clear background, and they record the user's face and surroundings. A glove works anywhere, in any light, and captures nothing except hand movement, which makes it acceptable in hospitals, offices and homes.

### Key Highlights

| | |
|---|---|
| 🎯 **93.8 %** accuracy | on a signer never seen during training (100 ISL words) |
| 📊 **0.932** macro F1 | every word counts equally |
| ⚡ **238 ms** mean latency | 95th percentile 264 ms, from end of sign to first sound |
| 🔁 **93.2 % ± 1.4 %** | leave-one-signer-out validation across 7 signers |
| 🗣️ **Hindi speech** | offline neural TTS with phrase cache, works without internet |
| 🔒 **Privacy-preserving** | no camera, no video, no cloud needed |

---

## ❓ Problem Statement

Deaf and hard-of-hearing people in India who communicate in ISL **cannot be understood by most hearing people**, and the country has only about **310 certified ISL interpreters**. That is roughly one interpreter for every several thousand ISL users.

Existing technical aids do not solve the problem:

- Most sign-recognition gloves are built for **American Sign Language**.
- They recognise only **static finger-spelled letters**, not words.
- They output **isolated words with no grammar**.
- They give **no output in an Indian language**.
- They cost between **₹15,000 and ₹2,50,000**.
- Camera-based systems add problems of **lighting, framing and privacy**.

**There is no affordable, portable device that converts ISL signs into natural spoken Hindi in real time.**

### Where the barrier hurts most

| Setting | Example |
|---|---|
| 🏥 Healthcare | A patient cannot describe chest pain to a doctor at 2 a.m. |
| 🎓 Education | Few teachers know ISL |
| 🏦 Employment and public services | Banks and government offices are hard to navigate |
| 🛒 Daily life | Shopping, travel and phone calls place a burden on family members |

For this reason, the vocabulary prioritises **health, emergency and daily-needs words**.

---

## 🧩 Challenges and Research Gaps

A review of glove-based, wearable and vision-based sign-language systems revealed seven clear gaps that this project addresses:

| # | Research gap | What exists today |
|---|---|---|
| 1 | **ISL is under-served** | Most wearables target ASL; almost no public ISL sensor datasets |
| 2 | **Letters instead of words** | Finger-spelling a conversation letter by letter is far too slow |
| 3 | **No sentence formation** | ISL grammar (SOV, question words at the end, no auxiliaries) differs from Hindi, so a raw word list is hard to understand |
| 4 | **No Indian-language speech** | Existing sign-to-speech gloves speak English |
| 5 | **Signer-dependent evaluation** | Testing on the same people used for training overstates accuracy |
| 6 | **Camera dependence and privacy** | Vision systems need controlled lighting and record the user's surroundings |
| 7 | **Cost** | Research and commercial gloves are expensive and hard to reproduce |

---

## 🎯 Objectives

The following objectives were approved by the mentor and the evaluation panel at the start of the project:

1. Design and build a **low-cost (under ₹5,000)** wearable glove with flex sensors and a six-axis IMU that streams hand data to a host over Bluetooth at **200 Hz**.
2. Create a **signer-independent ISL dataset** of 100 word-level gestures with about **45,000 labelled samples** from 5–8 signers.
3. Develop a **BiLSTM-based recogniser** with **> 92 % accuracy** and **macro F1 > 0.90** on unseen signers, with gesture segmentation error **< 2 frames**.
4. Implement an **NLP module** that converts recognised ISL gloss sequences into grammatically correct Hindi sentences.
5. Produce **Hindi voice output** and integrate all stages so that end-to-end latency is **< 300 ms**.

---

## 💡 Our Solution

The solution is a **seven-stage pipeline**:

```mermaid
flowchart LR
    A["1. SENSE<br/>Flex + IMU<br/>200 Hz"] --> B["2. TRANSMIT<br/>ESP32 → BLE<br/>10-frame packets"]
    B --> C["3. CLEAN SIGNAL<br/>Calibrate + filter"]
    C --> D["4. SEGMENT<br/>Motion-energy<br/>hysteresis"]
    D --> E["5. RECOGNISE<br/>BiLSTM<br/>100 words"]
    E --> F["6. FORM SENTENCE<br/>8 grammar rules<br/>ISL → Hindi"]
    F --> G["7. SPEAK<br/>Cached + offline<br/>Hindi TTS"]

    style A fill:#e3f2fd,stroke:#1976d2
    style B fill:#e3f2fd,stroke:#1976d2
    style C fill:#fff3e0,stroke:#f57c00
    style D fill:#fff3e0,stroke:#f57c00
    style E fill:#f3e5f5,stroke:#7b1fa2
    style F fill:#e8f5e9,stroke:#388e3c
    style G fill:#e8f5e9,stroke:#388e3c
```

| Stage | What happens |
|---|---|
| **1. Sense** | Flex sensors in voltage dividers capture finger bending; the MPU-6050 captures hand orientation and motion |
| **2. Transmit** | A hardware timer samples every 5 ms; 10 frames are packed into one 184-byte BLE notification (20 packets/s) |
| **3. Clean signal** | Per-user two-pose calibration, 5-point median filter, 4th-order Butterworth low-pass at 15 Hz, roll and pitch via a complementary filter |
| **4. Segment** | A motion-energy signal with two thresholds (hysteresis) finds the start and end of each sign |
| **5. Recognise** | The segment is resampled to 128 frames and classified by a two-layer BiLSTM into one of 100 words |
| **6. Form sentence** | Glosses are collected until a pause of more than 1.2 s; eight grammar rules and a 100-word lexicon produce Hindi |
| **7. Speak** | Hindi text is spoken from a phrase cache, otherwise synthesised by offline Indic TTS (gTTS as optional online fallback) |

The recognised words also appear **on screen** so both parties can confirm what was understood.

---

## 🏗️ System Architecture

### Three-layer architecture

Heavy computation stays on the host so the glove remains small, cheap and power-efficient. The narrow BLE interface means the host side can later move to a phone **without changing the glove**.

```mermaid
flowchart TB
    subgraph L1["🧤 SENSING LAYER (Glove)"]
        direction LR
        F["3 × Flex sensors<br/>index, middle, ring"]
        I["MPU-6050 IMU<br/>accel + gyro"]
        E["ESP32<br/>200 Hz sampler<br/>BLE GATT server"]
        F --> E
        I --> E
    end

    subgraph L2["💻 PROCESSING LAYER (Python host app)"]
        direction LR
        R["BLE client<br/>ring buffer"] --> P["Calibration<br/>+ filtering"]
        P --> S["Segmenter"]
        S --> C["BiLSTM<br/>TFLite"]
        C --> N["ISL → Hindi<br/>NLP module"]
        N --> T["Hindi TTS<br/>+ phrase cache"]
    end

    subgraph L3["🔊 OUTPUT LAYER"]
        direction LR
        SP["Speaker"]
        UI["On-screen Hindi text"]
        LG["Session logs"]
    end

    E == "BLE notifications<br/>20 packets/s" ==> R
    T --> SP
    N --> UI
    C --> LG

    style L1 fill:#e3f2fd,stroke:#1976d2
    style L2 fill:#fff8e1,stroke:#f9a825
    style L3 fill:#e8f5e9,stroke:#388e3c
```

### Data flow of one sign (sequence diagram)

```mermaid
sequenceDiagram
    autonumber
    actor Signer
    participant G as Glove (ESP32)
    participant H as Host: Pre-processor
    participant S as Segmenter
    participant M as BiLSTM Classifier
    participant B as Sentence Builder
    participant T as Hindi TTS
    actor Listener

    Signer->>G: Performs sign
    loop every 50 ms
        G->>H: BLE packet (10 frames)
    end
    H->>S: Calibrated and filtered frames
    S->>S: Energy above T_high for 5 frames → START
    S->>S: Energy below T_low for 16 frames → END
    S->>M: Gesture window (resampled to 128 frames)
    M->>B: Word + confidence (rejected if p < 0.6)
    Note over B: Collect words until pause > 1.2 s or END sign
    B->>T: Hindi sentence
    T->>Listener: Spoken Hindi audio
    T->>Signer: Text shown on screen
```

### Running-system workflow

```mermaid
flowchart TD
    Start([Glove switched on]) --> Adv[ESP32 advertises over BLE<br/>LED blinks]
    Adv --> Conn{Host connected?}
    Conn -- No --> Retry[Retry every 2 s] --> Conn
    Conn -- Yes --> Cal["Calibration<br/>flat hand 3 s → fist 3 s"]
    Cal --> Stream[Receive 50 ms packets<br/>fill gaps, normalise, filter]
    Stream --> Seg{Gesture<br/>detected?}
    Seg -- No --> Stream
    Seg -- Yes --> Rec[Resample to 128 frames<br/>BiLSTM inference, 9 ms]
    Rec --> Conf{Confidence<br/>≥ 0.6?}
    Conf -- No --> Q["Show '?'<br/>ask user to repeat"] --> Stream
    Conf -- Yes --> Show[Display word]
    Show --> Mode{Mode?}
    Mode -- Word --> Speak1[Speak word immediately]
    Mode -- Sentence --> Pause{Pause > 1.2 s<br/>or END sign?}
    Pause -- No --> Stream
    Pause -- Yes --> NLP[Apply grammar rules → Hindi]
    NLP --> Speak2[Speak sentence + log]
    Speak1 --> Stream
    Speak2 --> Stream
```

### Gesture segmentation state machine

Two thresholds (hysteresis) prevent a single noisy frame from starting or ending a sign. `T_high` and `T_low` are set during calibration as **3.5×** and **1.8×** the user's median rest energy.

```mermaid
stateDiagram-v2
    [*] --> REST
    REST --> REST: E ≤ T_high (reset counter)
    REST --> ACTIVE: E > T_high for N_on = 5 frames<br/>(start backdated by 5 frames)
    ACTIVE --> ACTIVE: buffer frames
    ACTIVE --> REST: E < T_low for N_off = 16 frames (80 ms)<br/>emit gesture, trim trailing rest
```

---

## 🔌 Hardware

### Current prototype

- **3 × 4.5-inch flex sensors** on the index, middle and ring fingers
- **MPU-6050** (accelerometer ±4 g, gyroscope ±500 °/s) on the back of the hand
- **ESP32-WROOM-32** (dual-core 240 MHz, 520 KB SRAM, BLE 4.2) on the wrist strap
- **3.7 V 1000 mAh Li-ion** cell with TP4056 charger, slide switch and 3.3 V LDO
- Voltage dividers soldered on a small perfboard on the back of the hand

> The thumb and little-finger channels (GPIO 33 and GPIO 36) are part of the design and **reserved for the next hardware revision**.

### Hardware interconnection

```mermaid
flowchart LR
    BAT["3.7 V Li-ion<br/>1000 mAh"] --> CHG["TP4056<br/>charger"] --> SW["Slide<br/>switch"] --> LDO["3.3 V<br/>LDO"]
    LDO --> ESP
    LDO --> IMU
    LDO --> DIV

    subgraph DIV["Voltage dividers (47 kΩ to GND)"]
        FX1["Flex 1 index"]
        FX2["Flex 2 middle"]
        FX3["Flex 3 ring"]
        FX4["Flex 4 thumb<br/>(planned)"]
        FX5["Flex 5 little<br/>(planned)"]
    end

    FX1 -- "GPIO 34" --> ESP
    FX2 -- "GPIO 35" --> ESP
    FX3 -- "GPIO 32" --> ESP
    FX4 -. "GPIO 33" .-> ESP
    FX5 -. "GPIO 36" .-> ESP
    IMU["MPU-6050<br/>I2C 0x68, 400 kHz"] -- "SDA 21 / SCL 22" --> ESP
    BAT -- "100k/100k divider<br/>GPIO 39" --> ESP
    ESP["ESP32<br/>BLE GATT server<br/>'SSG-ESP32'"] -- "BLE" --> HOST["Host laptop"]
```

### ESP32 pin assignment

| Signal | Pin | Notes |
|---|---|---|
| Flex 1 – index | GPIO 34 (ADC1_CH6) | Input-only, 12-bit, 11 dB attenuation |
| Flex 2 – middle | GPIO 35 (ADC1_CH7) | Input-only |
| Flex 3 – ring | GPIO 32 (ADC1_CH4) | – |
| Flex 4 – thumb *(planned)* | GPIO 33 (ADC1_CH5) | Reserved for next revision |
| Flex 5 – little *(planned)* | GPIO 36 (ADC1_CH0) | Reserved for next revision |
| MPU-6050 SDA / SCL | GPIO 21 / GPIO 22 | I2C fast mode, 400 kHz |
| Battery sense | GPIO 39 (ADC1_CH3) | Reported in status word |
| Status LED | GPIO 2 | Blinking = advertising, solid = connected |

### Flex-sensor voltage divider

```
V_out = 3.3 V × R_f / (R_flex + R_f),   R_f = 47 kΩ
```

A straight finger (≈ 25 kΩ) gives about **2.2 V**; a fully bent finger (≈ 100 kΩ) gives about **1.0 V**.

### Measured hardware performance

| Parameter | Measured |
|---|---|
| Sampling rate | 200.0 ± 0.4 Hz |
| BLE packet loss | 0.3 % at 5 m, 1.1 % at 10 m |
| Battery life | 6 h 20 min (mean current 148 mA) |
| Reconnection | Automatic within 5 s |

### Bill of materials

| # | Component | Qty | Cost (₹) |
|---|---|---|---|
| 1 | ESP32 | 1 | 800 |
| 2 | Flex sensors (set of three) | 1 set | 3,350 |
| 3 | Accelerometer / IMU | 1 | 850 |
| 4 | Hand glove | 1 | 600 |
| 5 | Wires | 1 | 230 |
| 6 | Resistors | 1 | 20 |
| 7 | Voltage divider circuit | 1 | 500 |
| | **Total (3-sensor prototype)** | | **₹6,350** |

> ⚠️ **Honest note on cost:** the current prototype costs **₹6,350**, which **exceeds the original ₹5,000 budget ceiling by ₹1,350 (27 %)**. It is still far cheaper than existing commercial devices (₹15,000 – ₹2,50,000). Further cost optimisation is part of future work. The cost excludes the host laptop.

---

## 📦 Dataset

| Property | Value |
|---|---|
| Vocabulary | **100 ISL words** (ISLRTC dictionary forms) |
| Signers | **7** (5 team members + 2 volunteers) |
| Repetitions | 65 per word per signer, over at least 3 sessions on different days |
| Raw recordings | 45,500 |
| After quality check | **45,000** labelled samples (500 removed: BLE gaps > 50 ms, saturated ADC, missing calibration, wrong sign) |
| Input shape | 128 time-steps × 11 features (3 flex + 6 IMU + roll + pitch) |
| Format | Parquet |

### Signer-independent split

The split is by **signer**, not by random sample, so no test data can leak into training.

```mermaid
pie showData title Samples per split (signer-independent)
    "Train: S1 to S5 (32,134)" : 32134
    "Validation: S6 (6,434)" : 6434
    "Test: S7 (6,432)" : 6432
```

### Vocabulary by category

| Category | Count | Examples |
|---|---|---|
| Greetings and courtesy | 10 | HELLO, THANK-YOU, SORRY, PLEASE, YES, NO |
| Pronouns and people | 14 | I, YOU, MOTHER, FATHER, DOCTOR, POLICE |
| Health and emergency | 16 | HELP, PAIN, FEVER, MEDICINE, HOSPITAL, EMERGENCY, AMBULANCE |
| Daily needs and actions | 20 | WATER, FOOD, EAT, GO, WANT, NEED, GIVE, PAY, MONEY, TOILET |
| Questions | 7 | WHAT, WHERE, WHEN, WHO, WHY, HOW, HOW-MUCH |
| Time | 9 | TODAY, TOMORROW, YESTERDAY, NOW, LATER |
| Descriptors and feelings | 14 | GOOD, BAD, HOT, COLD, HAPPY, SAD, HUNGRY, THIRSTY |
| Places, objects and work | 10 | SCHOOL, BOOK, OFFICE, BANK, SHOP, BUS, NAME |

### Data processing workflow

```mermaid
flowchart LR
    A["Recording script<br/>prompt + ISLRTC video"] --> B["Raw session<br/>9 channels @ 200 Hz"]
    B --> C["Calibrate<br/>(flat / fist)"]
    C --> D["Median + Butterworth<br/>filter"]
    D --> E["Segment<br/>gesture"]
    E --> F{"Label matches<br/>prompt?"}
    F -- No --> X["Discard"]
    F -- Yes --> G["Resample<br/>to 128 frames"]
    G --> H["Add roll + pitch<br/>→ 128 × 11"]
    H --> I["Parquet dataset"]
    I --> J["Training only:<br/>time-warp ±10 %<br/>scale ±10 %<br/>noise σ = 0.02"]
```

---

## 🧠 Algorithms and Methodology

The project is an **experimental investigation**. Its central hypothesis: *a BiLSTM trained on calibrated flex + IMU sequences can recognise word-level ISL signs from a signer it has never seen with more than 92 % accuracy, and the complete pipeline can speak the result in Hindi within 300 ms.*

### Eight-phase methodology

```mermaid
flowchart LR
    P1["1. Literature<br/>review"] --> P2["2. Requirement<br/>analysis"] --> P3["3. Hardware<br/>build"] --> P4["4. Data<br/>collection"]
    P4 --> P5["5. Signal<br/>processing"]
    P4 --> P6["6. Model<br/>training"]
    P4 --> P7["7. NLP + speech"]
    P5 --> P8["8. Integration<br/>and testing"]
    P6 --> P8
    P7 --> P8
```

Phases 5–7 ran in parallel after the dataset format was fixed. A pilot with 2 signers and 20 words fixed the sampling rate: 100 Hz lost detail in fast wrist movements, 400 Hz exceeded comfortable BLE throughput, so **200 Hz** was chosen.

### BiLSTM recogniser

```mermaid
flowchart LR
    IN["Input<br/>128 × 11"] --> B1["BiLSTM<br/>128 units / direction"] --> D1["Dropout"] --> B2["BiLSTM<br/>64 units / direction"] --> D2["Dropout"] --> DN["Dense<br/>128 units"] --> SM["Softmax<br/>100 classes"]
```

| Setting | Value |
|---|---|
| Parameters | 337,124 |
| Optimiser | Adam, lr = 1e-3, halved after 4 epochs without improvement |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size | 64, gradient-norm clipping at 1.0 |
| Early stopping | Stopped at epoch 47; best weights from epoch 39 restored |
| Export | TensorFlow Lite, dynamic-range quantisation: **1.35 MB → 0.36 MB** |
| Confidence threshold | Signs with softmax < 0.6 are rejected and the user is asked to repeat |

**Why bidirectional?** The identity of a sign often depends on how a movement *ends* as well as how it begins, and the full gesture window is available before classification.

### ISL → Hindi sentence formation

ISL and Hindi are both verb-final, but ISL places **time signs first**, **question words last**, and has **no auxiliary verbs, case markers or gender/tense inflection**. A rule-based module with a 100-entry lexicon handles this with eight rules:

| Rule | Description |
|---|---|
| **R1** Time first | A time sign at the start sets the tense and is moved after the subject |
| **R2** Question words | ISL question words come last; in Hindi they go before the verb and `?` is added |
| **R3** Dative subject | Need, desire, feeling and knowing take a dative subject: I + WANT → *मुझे … चाहिए* |
| **R4** Postpositions | Inserted from verb frames, e.g. body part + PAIN → *… में दर्द* |
| **R5** Copula | *है / हैं / था / थे* inserted for predicate adjectives and nouns |
| **R6** Verb agreement | Conjugated for person, number, tense and the user's gender setting |
| **R7** Politeness | YOU → *आप*; PLEASE + verb gives the polite imperative |
| **R8** Fallback | If no pattern matches, Hindi lemmas are output in SOV order |

**Examples**

| ISL gloss sequence | Generated Hindi | Rules |
|---|---|---|
| `I WATER WANT` | मुझे पानी चाहिए। | R3 |
| `YOU NAME WHAT` | आपका नाम क्या है? | R2, R5, R7 |
| `TOMORROW I HOSPITAL GO` | मैं कल अस्पताल जाऊँगा। | R1, R6 |
| `I HEAD PAIN` | मेरे सिर में दर्द है। | R3, R4, R5 |
| `DOCTOR WHERE` | डॉक्टर कहाँ है? | R2, R5 |
| `MEDICINE GIVE PLEASE` | कृपया दवाई दीजिए। | R7 |
| `I HUNGRY` | मुझे भूख लगी है। | R3, R5 |
| `HOW-MUCH MONEY` | कितने पैसे हुए? | R2 |

---

## 📈 Results

All results below are on **signer S7, who contributed no training data**, unless stated otherwise.

### Recognition performance

| Measure | Value |
|---|---|
| Top-1 accuracy | **93.8 %** |
| Top-3 accuracy | 98.6 % |
| Macro precision / recall | 0.936 / 0.934 |
| **Macro F1** | **0.932** |
| Words with F1 ≥ 0.90 | 72 of 100 (lowest: 0.78) |
| Accuracy after TFLite quantisation | 93.6 % |
| Rejected at p < 0.6 / accuracy on accepted signs | 2.1 % / 95.2 % |
| **Leave-one-signer-out (7 folds)** | **93.2 % ± 1.4 %** (range 90.6 % – 95.0 %) |
| Signer-dependent random split *(reference only)* | 97.9 % |
| Mean segmentation error (start / end) | **1.4 frames** (1.1 / 1.7) |
| Correctly detected signs / false triggers | 96.9 % / 1.2 % |

> 💡 The random, signer-dependent split gives **97.9 %**, which is **4.1 points higher** than the real signer-independent result. This is why we report signer-independent numbers: random splits overstate real-world performance.

### BiLSTM vs baseline models

All models used the same preprocessed windows and the same signer-independent split.

```mermaid
xychart-beta
    title "Accuracy on unseen signer (%)"
    x-axis ["SVM", "Random Forest", "1D-CNN", "LSTM", "BiGRU", "BiLSTM"]
    y-axis "Accuracy (%)" 70 --> 100
    bar [76.2, 81.5, 89.4, 90.7, 92.6, 93.8]
```

Classical models on hand-crafted statistics perform worst because summary statistics lose the *order* of movements. The BiLSTM is the only model that meets both the accuracy and F1 targets.

### Ablation study

| Configuration | Accuracy | Change |
|---|---|---|
| **Full system** | **93.8 %** | – |
| Without roll and pitch features | ≈ 91.9 % | −1.9 |
| Without augmentation | ≈ 90.2 % | −3.6 |
| Without per-user calibration | ≈ 88.7 % | **−5.1** (largest single loss) |
| Flex sensors only | 71.3 % | −22.5 |
| IMU only | 64.8 % | −29.0 |

*(Values marked ≈ are derived from the reported drops.)*

**Takeaways:** sensor fusion is essential (flex and IMU are complementary), and **per-user calibration matters more than model size**: it gained 5.1 points, versus 3.1 points for switching from LSTM to BiLSTM.

### Critical health and emergency words

| Word | Accuracy |
|---|---|
| HELP | 0.97 |
| EMERGENCY | 0.96 |
| BLOOD | 0.96 |

### Most confused word pairs

| Pair | Share of errors | Likely reason |
|---|---|---|
| SICK ↔ TIRED | 7–8 % | Same hand shape; differ in body location |
| PAIN ↔ INJURY | 5–6 % | Similar twisting finger motion |
| WANT ↔ NEED | 5 % | Small difference in movement direction |
| BROTHER ↔ SISTER | 4 % | Differ mainly in the non-dominant hand |
| HOSPITAL ↔ AMBULANCE | 4 % | Similar cross-shaped movement |
| WHAT ↔ HOW | 3 % | Open hand with a short rotation |

These confusions involve features a single-hand glove does not capture well (non-dominant hand, exact body location), which motivates the future work below.

### Latency (500 timed trials)

| Statistic | Value |
|---|---|
| **Mean** | **238 ms** |
| Median | 236 ms |
| 95th percentile | 264 ms |
| Maximum | 286 ms |
| Trials above 300 ms | **0** |

```mermaid
pie showData title Approximate latency budget (mean 238 ms)
    "Hindi speech synthesis" : 118
    "Segmenter rest period" : 80
    "Other: BLE, filtering, NLP, audio hand-off" : 31
    "BiLSTM inference" : 9
```

*The "Other" slice is the remainder (238 − 118 − 80 − 9). In sentence mode the mean is 251 ms.*

### Sentence formation and live use

| Test | Result |
|---|---|
| Grammatical Hindi (150 held-out gloss sequences, 2 native speakers) | **137 / 150 = 91.3 %** |
| Identical to the reference translation | 127 / 150 = 84.7 % |
| BLEU-4 | 0.68 |
| Live signs recognised (50 sentences, 172 signs) | 156 / 172 = **90.7 %** |
| Sentences spoken completely correctly | 39 / 50 = **78 %** |

Continuous signing is slightly harder than isolated signs because transitions between signs are shorter; in most remaining cases the meaning was still clear and the on-screen text let the signer repeat the wrong word.

### Testing summary

All **16 test cases passed** (power-up, sensor range, sampling rate, packet loss, reconnection, calibration, filtering, segmentation, no false triggers, recognition, rejection, sentence rules, offline speech, latency, 2-hour endurance, battery life).

| Requirement | Target | Measured | Result |
|---|---|---|---|
| PR-1 Accuracy (unseen signer) | > 92 % | 93.8 % | ✅ Met |
| PR-2 Macro F1 | > 0.90 | 0.932 | ✅ Met |
| PR-3 Segmentation error | < 2 frames | 1.4 frames | ✅ Met |
| PR-4 End-to-end latency (mean / p95) | < 300 ms | 238 / 264 ms | ✅ Met |
| PR-5 Packet loss at 5 m | < 1 % | 0.3 % | ✅ Met |
| PR-6 Battery life | > 5 h | 6 h 20 min | ✅ Met |
| PR-7 Inference time | < 20 ms | 9 ms | ✅ Met |

### Capability comparison with related work

Direct accuracy comparison is not meaningful because systems differ in language, vocabulary and test protocol, so we compare by capability.

| System | Sensing | Language | Unit | Sentences | Speech |
|---|---|---|---|---|---|
| Lee and Lee | Flex + pressure + IMU | ASL | Letters | No | No |
| Mummadi et al. | Finger IMUs | Fingerspelling | Letters | No | No |
| Wu et al. | IMU + sEMG | ASL | 80 words | No | No |
| Zhou et al. | Stretchable yarn sensors | ASL | 660 patterns | No | English |
| Kumar et al. | Leap Motion + Kinect | ISL | Words | No | No |
| INCLUDE | Video camera | ISL | 263 words | No | No |
| Camgoz et al. | Video camera | German SL | Sentences | Yes (text) | No |
| **Smart Speech Glove (ours)** | **Flex + IMU, no camera** | **ISL** | **100 words** | **Yes (Hindi)** | **Hindi** |

To our knowledge from the surveyed literature, this is the only system combining **camera-free sensing, ISL, word-level recognition, sentence formation and speech in an Indian language**. The glove of Zhou et al. reports higher accuracy (98.63 % on 660 ASL patterns) but needs custom-fabricated sensors and outputs English only.

---

## ✅ Objectives Validation

| # | Objective | Evidence | Status |
|---|---|---|---|
| 1 | Low-cost glove, flex + IMU, 200 Hz over Bluetooth | Built with 3 of 5 flex sensors; **₹6,350**; 200.0 ± 0.4 Hz; 0.3 % loss | 🟡 **Partially achieved** |
| 2 | Signer-independent dataset, 100 words, ~45,000 samples | 45,000 samples, 100 words, 7 signers | ✅ Achieved |
| 3 | Accuracy > 92 %, macro F1 > 0.90, segmentation < 2 frames | 93.8 %, 0.932, 1.4 frames; LOSO 93.2 % | ✅ Achieved |
| 4 | ISL → grammatical Hindi | 8 rules, 91.3 % grammatical, BLEU-4 0.68 | ✅ Achieved |
| 5 | Hindi voice output, latency < 300 ms | Mean 238 ms, p95 264 ms, max 286 ms | ✅ Achieved |

---

## 🛠️ Technical Challenges We Faced and How We Solved Them

| Challenge | Resolution |
|---|---|
| Flex sensor readings differed between sensors and drifted within a session | Two-pose calibration every session; median filtering; re-calibration prompt if rest values drift |
| ADC2 pins stopped working when Bluetooth was enabled | Moved all analogue inputs to ADC1 pins (GPIO 32–36) |
| BLE throughput dropped while the laptop scanned Wi-Fi | Packets of 10 frames, MTU 247, sequence counters with gap interpolation |
| Recording 45,000 samples with seven people | Recording script with prompts and reference videos; fixed weekly schedule; automatic quality checks |
| Fast signs were cut off at the start by the segmenter | Start of gesture backdated by N_on = 5 frames |
| Model over-fitted to the training signers | Signer-independent validation, augmentation, dropout, label smoothing, early stopping |
| Neural TTS too slow for long sentences | Phrase cache for frequent outputs; streaming of the first audio chunk |
| Hindi grammar (gender, dative subjects) is not present in ISL | Rule-based module with user gender setting and verb frames; native-speaker review |
| Wires breaking at finger joints | Strain relief with hot glue and tape; slack loops at the knuckles |

---

## ⚠️ Limitations

- **Cost:** ₹6,350 exceeds the original ₹5,000 target (see above).
- **Three flex sensors only:** thumb and little-finger sensors are designed but not yet fitted.
- **Single dominant hand:** signs that differ only in the non-dominant hand or body location are confused.
- **Pauses required:** users must pause ~80 ms between signs; fully continuous signing is not supported.
- **Vocabulary:** 100 words only; no finger-spelling of names; no facial expressions or other non-manual markers.
- **Calibration:** a 6-second calibration is needed every time the glove is put on.
- **Signers:** 7 signers, recorded indoors in a lab; regional sign variants may need more data.
- **Live sentences:** 78 % of full sentences were spoken completely correctly, below the isolated-sign accuracy.
- **Platform:** a laptop is required (Bluetooth 4.2+, Python 3.11, speaker within ~10 m); the mobile app is future work.

---

## 🔮 Future Work

- [ ] Complete the **five-sensor glove** (thumb + little finger; GPIO 33 and 36 already reserved) and retrain
- [ ] **Cost optimisation** to reach the original ₹5,000 target
- [ ] **Two-handed signs** using a second glove synchronised over BLE
- [ ] **Continuous signing** with a CTC-trained sequence model on unsegmented sentences
- [ ] **Larger vocabulary and more signers**, including Deaf native signers, in partnership with schools for the Deaf and ISLRTC
- [ ] **Android app** to replace the laptop, plus an on-glove **TinyML** model for very low latency
- [ ] **More Indian languages**: Punjabi, Tamil, Bengali using the same lexicon structure and Indic TTS voices
- [ ] **Two-way communication**: speech recognition showing the hearing person's reply as text or an animated ISL avatar
- [ ] **Flexible-PCB integration** for a comfortable, durable, washable glove

---

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Core ML | Python 3.11, TensorFlow 2 / Keras, TensorFlow Lite, PyTorch |
| Classical ML | scikit-learn (SVM, Random Forest baselines, metrics) |
| Data | pandas, NumPy, SciPy, PyArrow (Parquet) |
| Firmware | ESP32 (Arduino core / ESP-IDF), NimBLE, Wire (I2C) |
| Connectivity | Bleak (BLE client on host) |
| Speech | Indic TTS (offline), gTTS (online fallback) |
| Interface | Tkinter, Matplotlib |
| Hardware tools | Multimeter, soldering station, USB power meter |
| Collaboration | Git and GitHub, Google Colab, Google Drive |
| Documentation | Graphviz, draw.io |

**Standards followed:** Bluetooth Core 4.2, I2C (UM10204), IEC 62133-2 (battery safety), IEEE 830 (SRS), ISO/IEC/IEEE 29119-3 (testing), ISO 9241-210 (usability), ISO/IEC 25010 (software quality), Unicode Devanagari / UTF-8, PEP 8.

---

## 🚀 Getting Started

> ⚠️ **Edit this section to match your actual repository.** The folder names and commands below are a suggested layout; adjust them to your real file names.

### Prerequisites

- A Smart Speech Glove (ESP32 + 3 flex sensors + MPU-6050) flashed with the firmware
- Host computer with **Bluetooth 4.2+**, **Python 3.11** and a speaker
- Glove within about 10 m of the host

### Suggested repository structure

```
smart-speech-glove/
├── firmware/            # ESP32 sampling + BLE packetiser
├── host/                # Python host app (BLE client, DSP, segmenter, GUI)
├── models/
│   └── model.tflite     # quantised BiLSTM (0.36 MB)
├── nlp/
│   └── lexicon.json     # 100-word lexicon + grammar rules
├── training/            # Colab notebooks, baselines, ablations
├── data/                # dataset (Parquet) or download instructions
├── docs/                # report, diagrams
└── README.md
```

### Installation

```bash
git clone https://github.com/<your-username>/smart-speech-glove.git
cd smart-speech-glove

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

1. **Flash the firmware** to the ESP32 over USB-C (Arduino IDE or ESP-IDF). The LED blinks while the glove advertises as `SSG-ESP32`.
2. **Run the host application:**
   ```bash
   python host/main.py
   ```
3. **Connect.** The app scans for `SSG-ESP32`; the LED turns solid once connected.
4. **Calibrate** (every time you put the glove on): hold your hand **flat for 3 s**, then make a **fist for 3 s**.
5. **Sign.** Pause briefly between signs. Choose **Word mode** (each word is spoken immediately) or **Sentence mode** (a sentence is spoken after a pause of more than 1.2 s or the END sign).
6. Low-confidence signs show a **?**. Repeat the sign.

---

## 👥 Team

**CPG No. 2026-76 · BE Fourth Year, CSE / ENC · TIET, Patiala**

| Name | Roll No. | Role | Responsibilities |
|---|---|---|---|
| Arshnoor Singh | 102317161 | Hardware Lead | Sensors, circuit, glove assembly, firmware, power, BLE link |
| Nupur Pusha | 102315290 | NLP | ISL grammar study, lexicon, sentence rules, Hindi evaluation, TTS |
| Prabhleen Kaur | 102317143 | Machine Learning | Preprocessing, segmentation, BiLSTM, baselines, experiments |
| Ansh Madaan | 102317159 | Software | Host app, BLE client, GUI, integration, testing tools |
| Harshpreet | 102317160 | Documentation | Requirements, test plan and records, report, data-collection scheduling |

**Mentor:** Dr. Husanbir Singh Pannu, Assistant Professor, Computer Science and Engineering Department, TIET

---

## 🙏 Acknowledgements

We thank our mentor **Dr. Husanbir Singh Pannu** for his guidance on experimental design and honest evaluation; **Dr. Neeraj Kumar**, Head of the CSE Department, and the faculty and staff for laboratory facilities; the volunteers who recorded signs for the dataset; the native Hindi speakers who reviewed the output of the language module; and the **Indian Sign Language Research and Training Centre (ISLRTC)**, whose dictionary made it possible for us to learn the signs correctly.

---

<div align="center">

*Built to help every Deaf person be heard.* 🤟

</div>
