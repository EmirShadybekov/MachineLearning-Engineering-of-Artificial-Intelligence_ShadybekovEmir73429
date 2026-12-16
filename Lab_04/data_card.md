# Adult data card

[UCI Adult](https://archive.ics.uci.edu/dataset/2/adult), Barry Becker and Ronny Kohavi, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lab uses OpenML version 2 and renames the target to income.

The 48,842 records contain 14 features and one income category from 1994 US census data. The [pipeline](report.md) imputes missing fields, clips extremes, encodes categories and adds two features. The [SHA-256 digest](results/processed_hash.txt) covers the 34,165 × 107 transformed training feature matrix in row order.

The sample reflects historical pay differences and uneven group sizes. Occupation and relationship may reveal information about sensitive attributes. Combinations of demographics can also identify individuals. Use this dataset for coursework and aggregate comparisons. Do not use the labels for hiring, credit or eligibility decisions.
