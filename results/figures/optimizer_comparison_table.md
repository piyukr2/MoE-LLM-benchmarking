| Optimizer | Category | Final Train Loss | Final Val Loss | Final Val PPL | Avg tok/s | Peak Mem (MB) |
|---|---|---:|---:|---:|---:|---:|
| AdamW | scalar-based (baseline) | 4.9539 | 5.0978 | 163.66 | 10,977 | 6,708 |
| MARS | scalar-based, variance-reduced | 4.9784 | 5.1502 | 172.47 | 10,794 | 6,825 |
| Lion | scalar-based, memory-efficient | 5.5182 | 5.5754 | 263.85 | 10,961 | 6,604 |
| Muon | matrix-based | 5.1368 | 5.2400 | 188.66 | 10,489 | 6,677 |
