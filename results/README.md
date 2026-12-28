# Results of the full run (26 December 2026)

100 VisDrone val images (38 low, 38 medium, 24 high altitude), 2,257 people. Made with
`scripts/make_figures.py`. Picture audits are not committed (VisDrone images); the script
writes them to `outputs/figures/`.

**Chosen noise level: 10%**, the lowest within 2 points of the best attacked + purified recall.

| Recall at 10% noise | Clean | Clean + purified | Attacked | Attacked + purified |
| --- | --- | --- | --- | --- |
| Small (under 16 px) | 32% | 24% | 0% | 16% |
| Medium (16-32 px) | 64% | 55% | 0% | 44% |
| Large (32 px or more) | 79% | 75% | 0% | 64% |
| All | 59% | 52% | 0% | 42% |

- Purifying clean images costs small people about 24% of their recall (95% interval 15-33%),
  medium 14% (11-18%) and large 4% (1-8%). In percentage points, medium people lose slightly
  more (9.1) than small ones (7.7), because fewer small people were found to begin with.
- By altitude the relative loss is 10% low, 11% medium and 23% high (7-37%). High images hold
  mostly small people and are mostly straight-down views, so this is not a pure altitude effect.
- Among small people only, the loss is clear at medium and high altitude, not at low.
- Adaptive attack (30 crops, 356 people, 4-step purifier): recall 48% after the ordinary
  attack, 2% after the attack that accounts for purification. It was not tried against the
  20-step purifier used everywhere else.

"Lost" means the detector no longer finds the person. Some are still visible to a human.
Intervals resample whole images.

| File | Content |
| --- | --- |
| `plot1_clean_recall.png` | clean recall vs noise level, by size |
| `plot2_attacked_recall.png` | clean and attacked recall vs noise level, by size |
| `table1_size_altitude.csv` | recall by size and altitude at 10%; `erased_of_found` = share of people found on the clean image but not after purification |
| `table1_all_levels.csv` | the same at every noise level |
| `table2_adaptive_attack.csv` | ordinary vs adaptive attack |
| `recall_intervals.csv` | recall with 95% intervals, every condition |
| `per_person.csv`, `per_person_eot.csv` | found or missed, one row per person; read by `notebooks/final_report.ipynb` |
| `detections.csv` | detections, unmatched detections and seconds per image |
