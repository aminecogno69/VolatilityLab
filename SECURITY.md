# Security

Report a vulnerability through
[private vulnerability reporting](https://github.com/aminecogno69/VolatilityLab/security/advisories/new),
not in a public issue. Only the latest version receives fixes.

Pickle files are never read. Snapshots are Parquet and JSON files, checked against their hashes. The
hashes detect accidental changes. They do not prove who created a snapshot.
