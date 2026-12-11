# Production guide (round 14)

## Build the Rust core (optional, recommended)
Windows PowerShell:
```
pip install maturin
cd rust_core
maturin develop --release
python -c "import gridos_native; print('rust ok')"
```
`gridos.native_bridge.BACKEND` reports `rust` or `python`. Both give identical results (tested both ways).

## Licensing (vendor side)
```
gridos license keygen --out-dir keys            # keep keys/private.key OFFLINE
gridos license issue --key keys/private.key --customer "Acme DISCOM" --edition DISCOM_UTILITY --days 365 --out acme.lic
gridos license show @acme.lic --pubkey keys/public.key
```
Customer side: `GRIDOS_ENV=production`, `GRIDOS_LICENSE_FILE=acme.lic`, `GRIDOS_LICENSE_PUBKEY_FILE=public.key`. Locked routes answer `403 {"error":"LicenseScopeError", ...}`; `GET /api/license` feeds the UI. Revocation: pass `revoked_jti`; hardware binding: `--hw` + `LicenseManager(hw_id=...)`. Editions: DISCOM_UTILITY, TRANSMISSION_ISO, DATACENTER_MICROGRID, RENEWABLE_EV_VPP, ENTERPRISE_FULL (module lists in `licensing/editions.py`). Workers: register them with `WorkerRegistry`; unlicensed ones are never constructed.

## Region packs and 50/60 Hz
`configs/regions/{US_NA,EU_ENTSOE,MENA_GCC,MENA_GCC_60,IN_ASIA_AFRICA}.yaml` -> `regional_pack.activate_pack("US_NA")` sets `nominal` (frequency, omega, base MVA) and cross-checks pack, grid code and preset. For an installed wheel set `GRIDOS_CONFIGS` to the configs directory.

## Onboarding a country
```
gridos onboard --profile configs/onboarding/example_country/country.yaml all
gridos onboard --profile country.yaml map-tags | tune-physics | sync-protection | train-local-ai
```
Each step prints PASS/FAIL, exits non-zero on failure and with `--json` emits a machine-readable report. The example data are synthetic (`tools/make_example_onboarding.py`).

## Large networks
`from gridos.l1_twin.synthetic_grid import make_network; ac_power_flow_sparse(make_network(100_000))` (about 6 s with the Rust LU).
