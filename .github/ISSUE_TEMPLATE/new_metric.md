---
name: Propose a New Quant Metric or Indicator
about: Suggest a new pure-Python financial or risk function
title: "Implement <Metric Name>"
labels: good first issue, help wanted
---

### Proposed Function Signature
`metric_name(...) -> ...`

### Formula / Specification
Briefly describe the calculation and expected edge-case handling (`ValueError` conditions).

### Checklist
- [ ] Uses Python standard library only (no external dependencies)
- [ ] Exported in `src/open_quant_utils/__init__.py`
- [ ] Includes `pytest` unit tests for normal and invalid inputs
