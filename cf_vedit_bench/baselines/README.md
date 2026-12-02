# Baselines

- `copy_source.py`: copies each source clip unchanged. Without `--force-judge`,
  `score` assigns a fixed do-nothing anchor (0.30 on the real track) instead of
  calling a judge.
- `free_regen.py`: packages externally generated, source-free videos
  (`--generated-dir`); always scored by a real judge.

```bash
python3 baselines/copy_source.py --run-name copy_source
python3 bench.py score copy_source --judge vlm
```
