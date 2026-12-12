# GRID-OS live demo: Windows laptop, no internet, one click

Everything the demo shows runs on this laptop. All input data is **synthetic** (generated, flagged `SYN-` / `SYNTHETIC`); nothing is downloaded and nothing is sent out. The demo
blocks and counts any outbound connection and prints the count in the report (it must say 0).

## Quick start (Hinglish)
1. Project folder ko laptop par copy karo (jaise `C:\GridOS`). 
2. **Ek baar, internet wali machine par**: `MAKE_WHEELHOUSE.bat` double-click karo (same Windows 64-bit aur same Python version jo demo laptop par hai). Yeh `wheelhouse` folder banata hai.
3. Poora folder (wheelhouse ke saath) demo laptop par copy karo. **Demo laptop par**: `INSTALL_OFFLINE.bat` double-click karo (bina internet ke install hota hai).
4. Ab sirf `RUN_DEMO.bat` double-click karo. Report browser mein khul jaati hai. (`RUN_DEMO.bat USA`, `RUN_DEMO.bat EU`, `RUN_DEMO.bat fast` bhi chalta hai.)

## Step by step
**What you need once:** Windows 10/11 64-bit, Python 3.10-3.13 (python.org installer, tick "Add to PATH"). If the demo laptop has Python and the packages already (`numpy scipy networkx scikit-learn cryptography`), skip steps 2-3.

| Step | Where | Action |
|---|---|---|
| 1 | any | Copy the project folder to the laptop |
| 2 | machine WITH internet | double-click `MAKE_WHEELHOUSE.bat` (downloads `.whl` files into `wheelhouse\`; same Python version and Windows as the demo laptop) |
| 3 | demo laptop | copy the folder incl. `wheelhouse\`; double-click `INSTALL_OFFLINE.bat` (creates `.venv`, installs with `--no-index`) |
| 4 | demo laptop | double-click `RUN_DEMO.bat` |

The same from PowerShell (from the project folder):
```
$env:PYTHONPATH = "$PWD\src"
python -m gridos.demo                 # full demo, opens outputs\demo\<time>\demo_report.html
python -m gridos.demo --fast          # short
python -m gridos.demo --region USA    # EU, INDIA, GCC, NEPAL, KSA
python -m gridos.demo --serve         # afterwards start the dashboard on 127.0.0.1:8080 (needs fastapi+uvicorn, installed by requirements-demo.txt)
python -m gridos.api.stdlib_server    # REST + event-stream service for a SCADA/EMS integration demo, no extra packages (see docs/INTEGRATION.md)
```

## What runs (about 15 s on a fast machine, `--fast` about 5 s)
1. Preflight (Python, packages). 2. Region switch (`configs/region.yaml`). 3. Synthetic data through the real loaders (refinery, demand, transformer, wildfire, hydrogen, meters, templates).
4. Frequency event with synthetic inertia. 5. Total network outage. 6. Line-trip cascade (full mode). 7. **Wrong data / cut link / spoofed commands -> safe mode.** 8. False-data injection.
9. Refinery island from CSV. 10. Transformer / wildfire / hydrogen / meters. 11. Demand forecast from CSV. 12. Billing in five currencies (time-of-use + tax). 13. Prepaid smart meter. 14. Monte Carlo, 1000 random shocks (full mode). 15. Region-specific scenarios. 16. Per-tick execution time vs the 0.5 s budget.

## Switching region
Edit `configs\region.yaml` (`REGION: USA`), or `python -m gridos.sim.cli region --set EU`, or set `GRIDOS_REGION=EU`. USA: 60 Hz, dynamic line rating, data-centre peak shaving, wildfire shut-off.
EU: 50 Hz, curtailment optimiser, firm/non-firm connections, NIS2/GDPR checks. `region --list-features` lists every flag. See docs/REGION.md.

## If something fails
| Symptom | Fix |
|---|---|
| `Python was not found` | install Python 3.10+ from the python.org installer (offline installer on a USB stick), tick "Add to PATH" |
| `No module named numpy` (etc.) | run `INSTALL_OFFLINE.bat`; the wheelhouse must come from the same Python minor version (3.12 wheels do not install on 3.11) |
| `Preflight FAIL` | the lines list the missing package |
| An act shows FAIL | the demo continues; the red box in the report has the traceback. Send it to the developer. Exit code is non-zero |
| Browser does not open | open `outputs\demo\<latest>\demo_report.html` by hand (it is one self-contained file) |
| `--serve` says fastapi missing | optional; the report and the stdlib REST service do not need it |

## Before the session (checklist)
`python -m gridos.demo` once at home -> 100 % PASS; `python -m pytest -q` (optional: `pip install pytest hypothesis`, the `dev` extra; not needed for the demo); keep `outputs\demo\...\demo_report.html` as a backup to show if the laptop misbehaves.
Say clearly in the room: inputs are synthetic; results are simulation on stated assumptions, not field validation (README, "Honest scope notes").
## Industrial shadow and savings demo

Use the [industrial pilot guide](docs/INDUSTRIAL_PILOT.md) to start a factory meter or data center BMS replay in the React dashboard. The factory edition also offers a built-in month of load data for a one-click savings report.
