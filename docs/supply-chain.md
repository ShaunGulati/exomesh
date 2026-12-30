# Supply-chain checks

CI: `.github/workflows/security.yml`. Run from `spikes/iroh-ping`:

```sh
cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings
cargo deny --locked check                # advisories, licenses, bans, sources
cargo audit
cargo vet --locked
cargo auditable build --release --locked && cargo audit bin target/release/iroh-ping
cargo geiger --locked                    # report only
reachsec check                           # report only
```

## When `cargo vet` fails after a dependency change

1. `cargo vet suggest` lists what needs review.
2. Read the diff with `cargo vet diff <crate> <old> <new>`, then record it with `cargo vet certify`.
3. Use `cargo vet add-exemption` only when you accept the crate unreviewed.

The initial exemptions are **unaudited** crates, not approved ones. This includes Dependabot
pull requests: their new versions fail `cargo vet` until reviewed.

## Versions to bump by hand

Dependabot updates crates and actions, but not the tool versions, Rust toolchain, `reachsec`
commit or nightly pinned in the workflow.

## Repository settings (not stored in git)

Enable secret scanning with push protection, and require the `build`, `dependencies` and
`workflows` checks on `main`.
A pull request runs its own version of the workflow and policy files, so passing checks alone
do not show they were left intact. Also require review from code owners (`.github/CODEOWNERS`).
