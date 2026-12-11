# A Doorbell That Reads Your Hand Gesture
building a smart doorbell with a motion sensor. Visitors don't press a button;
they gesture at it. A 6-axis motion sensor (accelerometer and gyroscope, like an MPU6050),
read 50 times a second, and a small neural network running **on the ESP32-S3**, with no
cloud, must recognise six gestures:

| gesture | means at the door |
|---|---|
| idle | nobody there |
| wave | ring the bell |
| circle | leave a message |
| shake | urgent |
| knock | knock-knock |
| tilt | do not disturb |

The model will be deployed on ESP32-S3, the model weights shall be quantised then trained using the data, then using a stream of test samples the model accuracy is monitored on the basis of batches 

---

## Project Structure

| File or folder | What it contains | Purpose |
|---|---|---|
| `notebook/doorbell_gesture.ipynb` | The assignment notebook | Training, quantisation, board analysis, and target answers |
| `src/team_motion.py` | Synthetic Team 24 motion windows | Generates training and held-out examples |
| `src/export_model.py` | Model exporter | Writes a saved model into `src/doorbell_gesture/model.h` |
| `src/doorbell_gesture/` | ESP32-S3 sketch and inference headers | Runs the model on the board |
| `src/board_link.py` | Serial board interface | Sends commands and streams sensor windows |
| `src/run_on_board.py` | Board measurement runner | Records accuracy and timing results |
| `artifacts/` | Generated plots, model archives, and measurements | Keeps reusable outputs grouped by target and model |
| `tests/test_plot.py` | Target 3 and 4 plot/data generator and evidence check | Run `python tests/test_plot.py` to rebuild 13 figures and verify saved counts/confusions |
| `TEAMS.csv` | Team assignment list | Provides team numbers for the assignment |
| `docs/` | Target reports and supporting evidence | Records progress and measurements |
---

## Set up

1. Python 3.10 to 3.12, then:
   ```
   pip install numpy pyserial matplotlib torch jupyter
   ```
   The notebook also runs in **Google Colab** (upload it and the `team_motion.py` file from `src/`). Download the
   `.npz` files under `artifacts/models/`; the board steps need them on your laptop.
2. Arduino IDE with **esp32 by Espressif Systems 3.x**. No extra library: ESP-NN comes with it.
3. Open `src/doorbell_gesture/doorbell_gesture.ino`. In **Tools**, set:
   - Board: **ESP32S3 Dev Module**
   - USB CDC On Boot: **Enabled**
   - PSRAM: **OPI PSRAM**
4. Upload, then check:
   ```
   python src/board_link.py ports
   python src/board_link.py --port <PORT> info
   python src/run_on_board.py --team <your team> --port <PORT>
   ```
   You should see `model demo`, then accuracy and timing lines. Do this **on day one**, so
   board problems do not surprise you at the end.

---

## Targets

From the repository root, open `notebook/doorbell_gesture.ipynb`, set `TEAM`, and work in order. Running from the root keeps generated plots, model archives, and board results under `artifacts/`. Questions marked **Q** go in
your report.

- [x] **1. The sensor.** Plot one window of each gesture and describe what you see.
- [x] **2. The float model** (given). An MLP, 600 -> 64 -> 32 -> 6, about 41,000 parameters.
  Its accuracy is the baseline for everything after.
- [x] **3. Your quantiser** (TODOs 1 to 3). Symmetric per-tensor weights, calibrated activation
  ranges, an int32 bias, and an **integer-only forward pass**: the same maths the board runs.
  At 8 bits it must agree with the float model. If it does not, find the bug before going on.
- [x] **4. How low can you go?** PTQ at 8, 6, 4, 3 and 2-bit weights. Predict first, then measure.
- [ ] **5. The rescue** (TODO 4). `fake_quant` with the straight-through estimator, then
  quantisation-aware training. One plot of PTQ and QAT against bits.
- [ ] **6. Onto the board.** Four models: `float`, `ptq8`, `ptq2`, `qat2`. For each one:
  ```
  python src/export_model.py artifacts/models/model_ptq8.npz
  (upload src/doorbell_gesture/doorbell_gesture.ino)
  python src/run_on_board.py --team <your team> --port <PORT>
  ```
  `src/run_on_board.py` streams your 120 test windows to the board as if they came from the
  sensor, records every answer, and runs all the timing experiments for tasks 7 and 8.
  It saves `artifacts/target_6/results_<model>.json`. You also check that the board gives the **same answers
  as your own `int_forward`**.
- [ ] **7. Where does the model live?** The weights in **flash**, then copied to **internal SRAM**,
  then to **PSRAM**, each timed warm (cache full) and cold (cache emptied first). Which
  models fit where, and why the times differ.
- [ ] **8. Faster maths.** For int8 models, three kernels: your plain loop (`c`), Espressif's
  ESP-NN in portable C (`ansi`), and ESP-NN using the S3's vector instructions (`simd`).
  Speed-up, and why the answers are not always identical.
- [ ] **9. The verdict.** One table and one plot: every version against size, speed and accuracy.
  Which would you ship, with which placement and kernel, and why?

You can also try the board by hand: `python src/board_link.py --port <PORT> send "PLACE psram"`,
`send "KERNEL simd"`, `send "BENCH n=500 cold=1"`. The commands are listed at the top of
`src/doorbell_gesture/doorbell_gesture.ino`.

> **Clues.** Re-running the notebook gives exactly the same models, so board results stay
> valid; if you change anything before task 6, export and measure all four again. The
> board's timings change from run to run: run the script twice and see how much. Before you
> look at task 7 and 8 results, ask an LLM to predict them, and write the prediction down.

---

## Debugging

| You see | Try |
|---|---|
| `NotImplementedError: TODO ...` | A TODO you have not written yet. |
| An assert in a check cell fails | Read the message: usually a dtype (`Wq` must be `int8`, `bq` must be `int32`) or a value out of range. |
| int8 PTQ is far below float at 8 bits | A bug in your quantiser. Compare `Wq * w_scale` with `W`; check the bias units; cast to int32 before multiplying. |
| `src/export_model.py` refuses your file | Its message names the array and the problem. Fix the function that made it. |
| `no PONG` | Wrong port, a charge-only cable, or the sketch is not uploaded. Check USB CDC On Boot is Enabled. |
| `ERR place=sram ... not enough free memory` | That is a result, not a bug: write down how much was needed and how much was free. |
| `ERR ... float model: ESP-NN only runs int8 layers` | Also a result. `src/run_on_board.py` skips it for you. |
| `cold=1 needs PSRAM` | Set Tools > PSRAM: OPI PSRAM and upload again. |
| The board and your `int_forward` disagree with kernel `c` | Did you upload after exporting? Does `INFO` show the model you think? Did you re-run training after measuring? |
| PyTorch will not install | Use Colab for the notebook. Only the board steps need your laptop. |
