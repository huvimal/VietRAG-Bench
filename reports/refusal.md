# Refusal: what was tried

The refusal model decides whether the Labor Code covers a question at all. Everything below was chosen on the 80 dev questions (40 answerable, 8 outside the law, 32 more outside questions in `refusal_dev.txt`), using 5-fold cross-validation repeated with 5 seeds. The test set was scored once, after the choice.

## Dev, cross-validated

"Outside refused" is the share of outside questions refused at the threshold that keeps 90% of answerable ones.

| Setup | AUC | Outside refused |
| --- | ---: | ---: |
| Four retrieval features (previous model) | 0.864 | 0.645 |
| + best-clause coverage of the question | 0.865 | 0.615 |
| + share of question syllables the law never uses | 0.859 | 0.535 |
| Question text only, character 2-4-grams | 0.936 | 0.790 |
| Question text only, words and word pairs | 0.923 | 0.860 |
| **Retrieval features and character n-grams, averaged** | **0.957** | **0.810** |
| Retrieval features and word n-grams, averaged | 0.954 | 0.835 |

More retrieval features did not help. The errors were questions on nearby topics, such as unemployment benefits, voluntary social insurance or civil service pay: they share many words with the law, so retrieval scores them as covered. What separates them is the topic of the question itself, which the text model learns. The averaged setup with character n-grams had the highest AUC and was kept.

## Test, scored once

| Model | Outside the law refused | Valid questions wrongly refused |
| --- | ---: | ---: |
| Previous | 8/12 | 6/60 |
| **Current** | **11/12** | **1/60** |

Still wrong: "Mức lương tối thiểu vùng 1 hiện nay là bao nhiêu tiền?" is answered (the amount is set by a decree, not the Labor Code), and "Có thể dùng phụ lục để gia hạn hợp đồng không?" is refused.

## Limits

- 12 outside test questions is very few. One more or one fewer refusal moves the rate by 8 points.
- The same author wrote the dev and test questions. A text model can learn an author's choice of topics, so new users who ask about other topics may be refused or answered differently.
- The E5 mode still uses its previous refusal model until `python -m vietrag.evaluate --e5` is run again.
