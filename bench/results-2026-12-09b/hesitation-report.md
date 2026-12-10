prompts common to all sets: 36

### all

| setup | prompts | tokens | truncated | per 1K tokens (95% CI) | median per prompt | hmm | wait | actually | not_right | restart |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| half2 | 36 | 76196 | 2 | 2.85 (1.22-4.16) | 0.57 | 0.75 | 0.76 | 1.29 | 0.03 | 0.03 |
| fp32 | 36 | 82701 | 2 | 4.53 (2.08-6.93) | 0.77 | 1.34 | 1.28 | 1.58 | 0.02 | 0.30 |
| llama.cpp | 36 | 90938 | 4 | 5.28 (2.37-8.42) | 0.00 | 1.87 | 1.73 | 1.41 | 0.01 | 0.26 |

### reasoning on

| setup | prompts | tokens | truncated | per 1K tokens (95% CI) | median per prompt | hmm | wait | actually | not_right | restart |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| half2 | 24 | 66460 | 2 | 3.25 (1.52-4.68) | 1.08 | 0.86 | 0.86 | 1.47 | 0.03 | 0.03 |
| fp32 | 24 | 72920 | 2 | 5.12 (2.54-7.67) | 1.87 | 1.52 | 1.44 | 1.78 | 0.03 | 0.34 |
| llama.cpp | 24 | 80034 | 4 | 6.00 (2.90-9.37) | 1.60 | 2.12 | 1.96 | 1.60 | 0.01 | 0.30 |

### reasoning off

| setup | prompts | tokens | truncated | per 1K tokens (95% CI) | median per prompt | hmm | wait | actually | not_right | restart |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| half2 | 12 | 9736 | 0 | 0.10 (0.00-0.37) | 0.00 | 0.00 | 0.10 | 0.00 | 0.00 | 0.00 |
| fp32 | 12 | 9781 | 0 | 0.20 (0.00-0.51) | 0.00 | 0.00 | 0.10 | 0.10 | 0.00 | 0.00 |
| llama.cpp | 12 | 10904 | 0 | 0.00 (0.00-0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### paired: half2 minus fp32 (per-prompt rate difference, bootstrap over prompts)

- all: -1.69 per 1K (95% CI -3.35 to -0.28); half2 higher on 8, lower on 14 of 36 prompts
- reasoning on: -1.87 per 1K (95% CI -3.71 to -0.25); half2 higher on 7, lower on 12 of 24 prompts
- reasoning off: -0.10 per 1K (95% CI -0.44 to +0.25); half2 higher on 1, lower on 2 of 12 prompts

### paired: half2 minus llama.cpp (per-prompt rate difference, bootstrap over prompts)

- all: -2.43 per 1K (95% CI -4.84 to -0.24); half2 higher on 5, lower on 13 of 36 prompts
- reasoning on: -2.75 per 1K (95% CI -5.54 to -0.37); half2 higher on 4, lower on 13 of 24 prompts
- reasoning off: +0.10 per 1K (95% CI +0.00 to +0.37); half2 higher on 1, lower on 0 of 12 prompts

### paired: fp32 minus llama.cpp (per-prompt rate difference, bootstrap over prompts)

- all: -0.74 per 1K (95% CI -2.27 to +1.18); fp32 higher on 10, lower on 11 of 36 prompts
- reasoning on: -0.88 per 1K (95% CI -2.52 to +1.28); fp32 higher on 8, lower on 11 of 24 prompts
- reasoning off: +0.20 per 1K (95% CI +0.00 to +0.50); fp32 higher on 2, lower on 0 of 12 prompts

### per prompt (hits / tokens)

| id | half2 | fp32 | llama.cpp |
| --- | --- | --- | --- |
| c01 | 1 / 1740 | 6 / 1541 | 1 / 1554 |
| c02 | 8 / 2860 | 7 / 3745 | 7 / 3429 |
| c03 | 3 / 3370 | 5 / 2678 | 7 / 3529 |
| c04 | 2 / 1144 | 6 / 1350 | 1 / 1167 |
| c05 | 53 / 8192 | 79 / 8192 | 34 / 8192 |
| c06 | 2 / 1591 | 1 / 1825 | 2 / 1769 |
| c07 | 49 / 8192 | 124 / 8192 | 169 / 8192 |
| c08 | 6 / 2916 | 27 / 4115 | 8 / 1993 |
| c09 | 0 / 863 | 0 / 845 | 0 / 874 |
| c10 | 0 / 915 | 0 / 1005 | 0 / 1517 |
| c11 | 0 / 1830 | 0 / 1642 | 0 / 1689 |
| c12 | 0 / 404 | 0 / 449 | 0 / 446 |
| e01 | 7 / 3240 | 10 / 4930 | 48 / 8192 |
| e02 | 14 / 6510 | 22 / 6632 | 15 / 5684 |
| e03 | 9 / 2921 | 24 / 5697 | 25 / 4741 |
| e04 | 3 / 3778 | 1 / 3131 | 57 / 8192 |
| e05 | 50 / 5296 | 44 / 6543 | 90 / 8192 |
| e06 | 3 / 2775 | 2 / 2140 | 4 / 2495 |
| e07 | 3 / 3996 | 6 / 3935 | 8 / 4474 |
| e08 | 0 / 455 | 1 / 453 | 0 / 433 |
| e09 | 0 / 1062 | 0 / 1099 | 0 / 1264 |
| e10 | 0 / 1138 | 1 / 1307 | 0 / 1707 |
| e11 | 0 / 517 | 0 / 552 | 0 / 557 |
| e12 | 0 / 778 | 0 / 694 | 0 / 675 |
| m01 | 1 / 1039 | 1 / 823 | 1 / 983 |
| m02 | 0 / 300 | 0 / 301 | 0 / 311 |
| m03 | 0 / 596 | 0 / 647 | 0 / 647 |
| m04 | 0 / 934 | 0 / 891 | 0 / 954 |
| m05 | 0 / 1324 | 0 / 1203 | 0 / 1103 |
| m06 | 2 / 1800 | 1 / 2025 | 3 / 2240 |
| m07 | 0 / 681 | 0 / 662 | 0 / 720 |
| m08 | 0 / 893 | 1 / 1026 | 0 / 887 |
| m09 | 0 / 372 | 6 / 696 | 0 / 394 |
| m10 | 0 / 724 | 0 / 724 | 0 / 775 |
| m11 | 1 / 564 | 0 / 527 | 0 / 476 |
| m12 | 0 / 486 | 0 / 484 | 0 / 491 |
