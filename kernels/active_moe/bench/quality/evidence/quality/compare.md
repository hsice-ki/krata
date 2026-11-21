
## evidence/quality/q-ref2.json against evidence/quality/q-ref.json

| prompt | tokens ref | tokens cur | first diff (char) | first diff (word) | word match |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 256 | 256 | identical | identical | 1.000 |
| prose | 162 | 162 | identical | identical | 1.000 |
| list | 219 | 219 | identical | identical | 1.000 |
| math | 256 | 256 | identical | identical | 1.000 |
| qa | 71 | 71 | identical | identical | 1.000 |
| summary | 73 | 73 | identical | identical | 1.000 |
| translation | 39 | 39 | identical | identical | 1.000 |
| chat | 256 | 256 | identical | identical | 1.000 |

## evidence/quality/q-slots.json against evidence/quality/q-ref.json

| prompt | tokens ref | tokens cur | first diff (char) | first diff (word) | word match |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 256 | 247 | 52 | 7 | 0.888 |
| prose | 162 | 141 | 43 | 8 | 0.289 |
| list | 219 | 209 | 41 | 8 | 0.380 |
| math | 256 | 256 | identical | identical | 1.000 |
| qa | 71 | 77 | 274 | 43 | 0.746 |
| summary | 73 | 73 | 355 | 60 | 0.952 |
| translation | 39 | 39 | identical | identical | 1.000 |
| chat | 256 | 256 | 573 | 92 | 0.886 |

## evidence/quality/q-res5.json against evidence/quality/q-ref.json

| prompt | tokens ref | tokens cur | first diff (char) | first diff (word) | word match |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 256 | 256 | 52 | 7 | 0.974 |
| prose | 162 | 162 | 680 | 113 | 0.952 |
| list | 219 | 220 | 3 | 1 | 0.416 |
| math | 256 | 256 | 330 | 52 | 0.795 |
| qa | 71 | 77 | 274 | 43 | 0.746 |
| summary | 73 | 77 | 135 | 24 | 0.938 |
| translation | 39 | 39 | identical | identical | 1.000 |
| chat | 256 | 256 | 342 | 58 | 0.374 |

## accuracy

evidence/quality/q-ref.json: 40/40
evidence/quality/q-ref2.json: 40/40
evidence/quality/q-slots.json: 40/40
evidence/quality/q-res5.json: 40/40
evidence/quality/q-ref2.json: 0 of 40 answers differ in text from the reference
evidence/quality/q-slots.json: 0 of 40 answers differ in text from the reference
evidence/quality/q-res5.json: 0 of 40 answers differ in text from the reference
