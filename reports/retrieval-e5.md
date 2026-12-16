# Retrieval results

Chosen on dev: **Hybrid bigram + E5 + glossary**

## Test (60 answerable questions)

| Configuration | Article@1 | Article@3 | Article@5 | MRR@10 | Evidence@1 | Evidence@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 syllable | 0.417 | 0.633 | 0.733 | 0.551 | 0.383 | 0.633 | 0.3 |
| BM25 word (underthesea) | 0.350 | 0.583 | 0.683 | 0.489 | 0.283 | 0.533 | 0.6 |
| BM25 bigram | 0.417 | 0.567 | 0.650 | 0.529 | 0.350 | 0.600 | 0.4 |
| LSA | 0.433 | 0.583 | 0.683 | 0.535 | 0.350 | 0.617 | 2.0 |
| Hybrid bigram + LSA | 0.433 | 0.650 | 0.750 | 0.553 | 0.350 | 0.667 | 2.5 |
| BM25 bigram + glossary | 0.533 | 0.800 | 0.850 | 0.675 | 0.450 | 0.767 | 0.5 |
| BM25 word + glossary | 0.600 | 0.817 | 0.900 | 0.718 | 0.483 | 0.767 | 0.8 |
| Hybrid bigram + LSA + glossary | 0.600 | 0.817 | 0.850 | 0.709 | 0.467 | 0.800 | 2.7 |
| E5-small | 0.517 | 0.733 | 0.783 | 0.635 | 0.417 | 0.750 | 17.6 |
| Hybrid bigram + E5 + glossary | 0.700 | 0.817 | 0.867 | 0.777 | 0.617 | 0.833 | 19.7 |

## Dev (40 answerable questions)

| Configuration | Article@1 | Article@3 | Article@5 | MRR@10 | Evidence@1 | Evidence@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 syllable | 0.500 | 0.675 | 0.750 | 0.617 | 0.425 | 0.625 | 0.3 |
| BM25 word (underthesea) | 0.425 | 0.650 | 0.750 | 0.556 | 0.400 | 0.675 | 0.6 |
| BM25 bigram | 0.550 | 0.775 | 0.800 | 0.653 | 0.525 | 0.675 | 0.4 |
| LSA | 0.525 | 0.600 | 0.675 | 0.593 | 0.400 | 0.550 | 2.0 |
| Hybrid bigram + LSA | 0.500 | 0.700 | 0.725 | 0.619 | 0.400 | 0.625 | 2.5 |
| BM25 bigram + glossary | 0.650 | 0.925 | 0.950 | 0.777 | 0.550 | 0.825 | 0.5 |
| BM25 word + glossary | 0.625 | 0.900 | 0.925 | 0.742 | 0.600 | 0.775 | 0.8 |
| Hybrid bigram + LSA + glossary | 0.650 | 0.875 | 0.900 | 0.760 | 0.450 | 0.775 | 2.7 |
| E5-small | 0.625 | 0.800 | 0.825 | 0.709 | 0.550 | 0.800 | 17.6 |
| Hybrid bigram + E5 + glossary | 0.700 | 0.900 | 0.950 | 0.800 | 0.650 | 0.925 | 19.7 |

## 95% bootstrap intervals for the chosen configuration (test)

- article@1: 0.583 to 0.817
- article@5: 0.783 to 0.950
- evidence@5: 0.733 to 0.917

## Refusal

Fitted on 80 dev questions, out-of-fold AUC 0.913, threshold 0.45.

- Test questions outside the law, refused: 10/12
- Test questions inside the law, wrongly refused: 8/60

## Test questions missed at 5

- q009: Đang thử việc mà muốn nghỉ ngang thì có phải đền tiền không? Expected Điều 27, got [40, 41, 37, 34, 39]
- q011: Nơi tuyển dụng bắt đặt cọc tiền trước khi vào làm thì có hợp pháp không? Expected Điều 17, got [152, 13, 11, 41, 61]
- q012: Tôi đi làm cùng lúc cho hai công ty có được không? Expected Điều 19, got [53, 41, 154, 52, 153]
- q031: Bị cho nghỉ việc trái luật thì tôi được bồi thường những gì? Expected Điều 41, got [40, 39, 34, 37, 38]
- q036: Công ty không chịu chốt sổ bảo hiểm khi tôi nghỉ việc, luật quy định thế nào? Expected Điều 48, got [37, 45, 36, 35, 34]
- q037: Doanh nghiệp phá sản thì lương của nhân viên có được trả trước không? Expected Điều 48, got [56, 41, 99, 94, 100]
- q043: Tôi nhờ vợ đi nhận lương hộ có được không? Expected Điều 94, got [139, 115, 41, 58, 207]
- q096: Work permit của người nước ngoài có hiệu lực mấy năm? Expected Điều 155, got [156, 34, 153, 154, 151]
