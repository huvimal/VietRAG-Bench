# Retrieval results

Chosen on dev: **BM25 bigram + glossary**

## Test (60 answerable questions)

| Configuration | Article@1 | Article@3 | Article@5 | MRR@10 | Evidence@1 | Evidence@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 syllable | 0.417 | 0.633 | 0.733 | 0.551 | 0.383 | 0.633 | 0.3 |
| BM25 word (underthesea) | 0.350 | 0.583 | 0.683 | 0.489 | 0.283 | 0.533 | 0.6 |
| BM25 bigram | 0.417 | 0.567 | 0.650 | 0.529 | 0.350 | 0.600 | 0.4 |
| LSA | 0.433 | 0.583 | 0.683 | 0.535 | 0.350 | 0.617 | 2.5 |
| Hybrid bigram + LSA | 0.433 | 0.650 | 0.750 | 0.553 | 0.350 | 0.667 | 3.0 |
| BM25 bigram + glossary | 0.533 | 0.800 | 0.850 | 0.675 | 0.450 | 0.767 | 0.6 |
| BM25 word + glossary | 0.600 | 0.817 | 0.900 | 0.718 | 0.483 | 0.767 | 0.8 |
| Hybrid bigram + LSA + glossary | 0.600 | 0.817 | 0.850 | 0.709 | 0.467 | 0.800 | 2.8 |

## Dev (40 answerable questions)

| Configuration | Article@1 | Article@3 | Article@5 | MRR@10 | Evidence@1 | Evidence@5 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 syllable | 0.500 | 0.675 | 0.750 | 0.617 | 0.425 | 0.625 | 0.3 |
| BM25 word (underthesea) | 0.425 | 0.650 | 0.750 | 0.556 | 0.400 | 0.675 | 0.6 |
| BM25 bigram | 0.550 | 0.775 | 0.800 | 0.653 | 0.525 | 0.675 | 0.4 |
| LSA | 0.525 | 0.600 | 0.675 | 0.593 | 0.400 | 0.550 | 2.5 |
| Hybrid bigram + LSA | 0.500 | 0.700 | 0.725 | 0.619 | 0.400 | 0.625 | 3.0 |
| BM25 bigram + glossary | 0.650 | 0.925 | 0.950 | 0.777 | 0.550 | 0.825 | 0.6 |
| BM25 word + glossary | 0.625 | 0.900 | 0.925 | 0.742 | 0.600 | 0.775 | 0.8 |
| Hybrid bigram + LSA + glossary | 0.650 | 0.875 | 0.900 | 0.760 | 0.450 | 0.775 | 2.8 |

## 95% bootstrap intervals for the chosen configuration (test)

- article@1: 0.400 to 0.650
- article@5: 0.750 to 0.933
- evidence@5: 0.650 to 0.867

## Refusal

Fitted on 80 dev questions, out-of-fold AUC 0.963, threshold 0.45.

- Test questions outside the law, refused: 11/12
- Test questions inside the law, wrongly refused: 1/60

## Test questions missed at 5

- q003: Công ty cứ ký hợp đồng 1 năm nhiều lần liên tiếp có được không? Expected Điều 20, got [149, 113, 151, 43, 16]
- q009: Đang thử việc mà muốn nghỉ ngang thì có phải đền tiền không? Expected Điều 27, got [40, 41, 138, 39, 38]
- q011: Nơi tuyển dụng bắt đặt cọc tiền trước khi vào làm thì có hợp pháp không? Expected Điều 17, got [152, 13, 145, 140, 11]
- q012: Tôi đi làm cùng lúc cho hai công ty có được không? Expected Điều 19, got [168, 56, 58, 154, 139]
- q023: Hợp đồng 2 năm, muốn nghỉ giữa chừng thì cần báo công ty trước mấy ngày? Expected Điều 35, got [41, 27, 109, 37, 113]
- q024: Công ty trả lương trễ liên tục, tôi nghỉ luôn không báo trước được không? Expected Điều 35, got [139, 40, 41, 111, 97]
- q036: Công ty không chịu chốt sổ bảo hiểm khi tôi nghỉ việc, luật quy định thế nào? Expected Điều 48, got [37, 45, 36, 41, 188]
- q086: Công ty bắt tôi tạm ngưng làm việc để điều tra thì tối đa bao lâu? Expected Điều 128, got [101, 113, 155, 30, 61]
- q096: Work permit của người nước ngoài có hiệu lực mấy năm? Expected Điều 155, got [156, 34, 153, 154, 157]
