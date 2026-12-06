.PHONY: native-test native-conformance ui-build ui-test install test test-fast demo video serve fuzz fuzz-cov sbom release-build release-verify smoke-dashboard v07 v08 audit config-check data-templates hil-test hil-run studies docker deploy
install:
	pip install -e ".[api,render,dev,iec61850,fuzz,supply]"
test:
	pytest -q
demo:
	gridos run all
v07:
	gridos run v0.7
video:
	gridos render --seconds 120
serve:
	gridos serve --port 8080
fuzz:
	gridos fuzz all --iterations 200000
fuzz-cov:
	@for t in hdlc cosim goose dlms_parse dlms_server sep2 batch pki ledger snapshot scenario; do python tools/fuzz/atheris_harness.py $$t -max_total_time=60 -verbosity=0 corpus/$$t || exit 1; done
sbom:
	python tools/sbom.py -o dist/gridos-sbom.cdx.json
release-build:
	python tools/release.py build --out dist
release-verify:
	python tools/release.py verify --pub release.pub --out dist
smoke-dashboard:
	cd tools && npm ci --no-audit --no-fund
	GRIDOS_ADMIN_PASSWORD=smoke-admin-pass-1 gridos serve --port 8098 & sleep 5; node tools/dashboard_smoke.mjs http://127.0.0.1:8098; node tools/dashboard_v2_smoke.mjs http://127.0.0.1:8098 admin smoke-admin-pass-1; kill %1
v08:
	gridos run v0.8
test-fast:
	pytest -q -x --deselect tests/test_area_sweeps.py --deselect tests/test_uc.py
audit:
	python tools/audit.py --python
config-check:
	@for f in configs/*.toml; do echo $$f; gridos config-check $$f > /dev/null || exit 1; done
data-templates:
	gridos data-templates data_templates
hil-test:
	GRIDOS_HIL=1 GRIDOS_CONFIG=configs/gridos.toml pytest -q -m hil tests/hil
hil-run:
	gridos hil-run --config configs/gridos.toml --seconds 10
studies:
	mkdir -p out && for s in 1 2 3 4; do python tools/run_study.py n2-ac --shard $$s/4 --out out/n2ac-$$s.json & done; wait; python tools/run_study.py merge out/n2ac-*.json --out out/n2ac-merged.json
docker:
	docker compose build && docker compose up -d
deploy:
	sudo bash ci/scripts/deploy.sh .
native-conformance:
	python tools/native_conformance.py
	python tools/ui_fixtures.py
native-test:
	python tools/native_conformance.py --check
	cd native && cargo test --release --locked
	cd native/meter-gateway && gofmt -l . | (! grep .) && go vet ./... && go test -race -count=1 ./...
	cd ui && npm ci --no-audit --no-fund && npm run typecheck && npm test
ui-build:
	cd ui && npm ci --no-audit --no-fund && npm run build
ui-test:
	cd ui && npm test
