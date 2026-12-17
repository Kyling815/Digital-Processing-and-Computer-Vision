# Independent external data

Acquisition candidates and the durable human-review ledger are in `acquisition/`. Public
images live in `images/` and are excluded from Git. The benchmark manifests
`negative_development.csv`, `negative_validation.csv`, and `external_test.csv`
are generated only from explicitly accepted, validated rows. They currently contain
headers and **zero verified images**.

See [the acquisition workflow](acquisition/README.md) for source attribution,
counts, integrity findings, review instructions, and reproduction commands.
The benchmark remains gated by `scripts/validate_iteration4_data.py`.
