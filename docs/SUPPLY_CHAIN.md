# Supply chain: fuzzing, SBOM, signed releases

**Fuzzing.** `gridos fuzz all` (black-box, deterministic) and `python tools/fuzz/atheris_harness.py <target>` (coverage-guided, libFuzzer; nightly in `.github/workflows/fuzz.yml`).
Targets: hdlc, cosim, goose, dlms_parse, dlms_server, sep2, batch, pki, ledger, snapshot, scenario. Crash inputs go to `tests/fuzz_corpus/<target>/` and are replayed in the test-suite.
Black-box fuzzing found the v0.6 HDLC bug in ~10k inputs; coverage-guided fuzzing found two DLMS crashes the black-box one missed.

**SBOM.** `python tools/sbom.py -o dist/gridos-sbom.cdx.json` (CycloneDX 1.5, from installed metadata, transitive, markers evaluated; checked against `cyclonedx-py`).

**Signed releases.** CI (`release.yml`, on a `v*` tag): tests -> reproducible build (`SOURCE_DATE_EPOCH` = commit time) -> SBOM -> manifest -> SLSA provenance attestation -> Sigstore keyless signatures. Verify with `cosign verify-blob` / `gh attestation verify` (commands at the end of the workflow).
Air-gapped delivery: `python tools/release.py keygen|build|sign|verify` with an offline Ed25519 key (key must be mode 0600). Verification checks the signature, every file hash and size, no unlisted files, the SBOM, and version == pyproject.

**Not in scope here:** key custody/rotation, vulnerability scanning (`pip-audit` in CI is a one-line addition), SLSA level claims beyond what the workflow produces.
