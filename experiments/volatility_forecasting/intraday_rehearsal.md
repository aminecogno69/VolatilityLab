# Versions and rehearsal of the intraday study

This page changes, unlike [the protocol](intraday_protocol.md). It holds no rule and no VOLARE value.

## Versions of the protocol

| Date | SHA-256 of `intraday_protocol.md` | State |
| --- | --- | --- |
| 2026-12-25 | `9f42c246df2a6f2155863af07eeebeb4f919499b2c75ce073ce23ee7d0944523` | **Frozen, the one to use** |
| 2026-12-24 | `2aec457db947eb6778038b75ae17a66311612d05dbfe96d5a27d806f949cb711` | Frozen, replaced: three wrong figures about bitcoin. Kept in [intraday_protocol_2026-12-24.md](intraday_protocol_2026-12-24.md) |
| 2026-12-23 | `bb8e2771e51d5ca5b0093b0ebc32044675e160a24dab2e86cd2784683b7c8ebb` | Draft, commit `8ac0f9c` |
| 2026-12-23 | `0e7c58f0ec69cd1b0d53e6e1e693cae3b9ce0ae9aaa4a1efa527cbbfca94823b` | Draft, commit `6cf9d5e` |
| 2026-12-23 | `be71771e58d7ceb1f18dca9f630135dbcd69d1626b0528f575105dd9b9889579` | Draft, commit `20080b7` |
| 2026-12-23 | `d0ebecbc1c4e8f38ff959ee67a6e9a91d24c9679ecac4292f2144383a6fac3a1` | Draft, commit `7161a35` |
| 2026-12-23 | `e09ff26a39b86bf112365d3a7a1b6925ed9455d50b8b2e716eb3fb91e1003ebc` | Draft, commit `fdb2ff0` |
| 2026-12-23 | `f93a5d34ede89893306badaa8ad7c76639122bf3fef38ad4b242bcaa8ad077a4` | Draft, commit `6d08b3e` |
| 2026-12-23 | `a4023ca10b849d863e698be2e54e3a0ce03422637109b76f8be6b7075c3083cc` | Draft, commit `394fb28` |

`git show COMMIT:experiments/volatility_forecasting/intraday_protocol.md | shasum -a 256` gives each draft
and its SHA-256 again.

## Library

**Not fixed yet.** The study waits for the last commit of
[pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33). Its commit and its SHA-256 will be
written here, after a rehearsal with the same files.

`run --library` asks for this SHA-256. From the root of the repository, this prints it:

```bash
(cd src/volatilitylab && find . -name '*.py' | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) | shasum -a 256
```
