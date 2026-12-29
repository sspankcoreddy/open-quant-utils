# open-quant-utils

Zero-dependency, pure Python functions for quantitative finance, technical indicators, and risk management math.

## Why this repo exists

- **No heavy dependencies:** Pure Python standard library only.
- **Fully tested:** Every function includes unit tests for normal cases and edge cases.
- **Modular:** Each metric or indicator is self-contained and easy to audit.

## Quick Example

```python
from open_quant_utils import position_size

units = position_size(
    account_equity=10_000,
    risk_fraction=0.01,
    entry_price=100.0,
    stop_price=95.0,
)

print(units)  # 20.0
```

## Contributing

We welcome new indicators, risk metrics, and portfolio math functions!

Check the [open issues](https://github.com/sspankcoreddy/open-quant-utils/issues) labeled `good first issue` and read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.
