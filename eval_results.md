# RAG Retrieval Evaluation Results

## Evaluation setup

The baseline uses dense embedding retrieval. The upgraded system combines dense retrieval and BM25 keyword retrieval with Reciprocal Rank Fusion.

## Summary

| Setup | Retrieval hit rate | Faithfulness |
|---|---:|---:|
| Baseline dense retrieval | 5/5 (100%) | 5/5 (100%) |
| Hybrid dense + BM25 | 5/5 (100%) | 5/5 (100%) |

## Per-question results

| Question | Expected | Baseline retrieved | Baseline hit | Baseline faithful | Hybrid retrieved | Hybrid hit | Hybrid faithful |
|---|---|---|---:|---:|---|---:|---:|
| 0x80070005? | kb-08 | kb-08, kb-02, kb-07 | Yes | Yes | kb-08, kb-02, kb-07 | Yes | Yes |
| Where can employees park after 6pm on weekdays? | kb-01 | kb-01, kb-09, kb-03 | Yes | Yes | kb-01, kb-07, kb-04 | Yes | Yes |
| How far in advance must annual leave be requested? | kb-03 | kb-03, kb-10, kb-06 | Yes | Yes | kb-03, kb-10, kb-06 | Yes | Yes |
| How do I cancel my subscription? | kb-05 | kb-05, kb-04, kb-07 | Yes | Yes | kb-05, kb-04, kb-07 | Yes | Yes |
| Which laptop folders are included in the automatic cloud backup? | kb-09 | kb-09, kb-05, kb-06 | Yes | Yes | kb-09, kb-05, kb-08 | Yes | Yes |

## Conclusion

The hybrid upgrade produced a flat result on this small evaluation set. Both setups received the same hit-rate and faithfulness scores, so the measurements do not show an improvement.
